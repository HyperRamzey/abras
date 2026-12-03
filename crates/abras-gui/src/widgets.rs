//! The two widgets that are not just controls: the per-file level cards and the
//! file browser.
//!
//! A card shows one file's ten levels — the same eight input slots plus the two
//! outputs the Windows VST insert exposed, peak-hold with a 300 ms fall — because a
//! person calibrating a headphone curve needs the reference they had in the plugin,
//! not a different picture of the same numbers. Levels arrive already in the
//! plugin's parameter space via [`Meters::param`], so nothing drawn here can invent
//! its own curve.
//!
//! There is one card per file that is rendering, not one per application, because
//! a shared meter would show the loudest of several different pieces of music at
//! once — a level that belongs to none of them.
//!
//! The file browser exists because a native dialog on Linux means GTK or an XDG
//! portal, and this project promises to run on a plain Wayland or dwm session.
//! A pure-egui browser has no such dependency.

use abras_core::batch;
use abras_core::mask::Slot;
#[cfg(test)]
use abras_core::meter::TOTAL;
use abras_core::meter::{IN_CHANNELS, Meters, OUT_CHANNELS};
use abras_core::plus::PlusCfg;
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Ui, Vec2};
use std::path::{Path, PathBuf};

/// dB grid lines, drawn where the eye expects them. -60 is the floor the parameter
/// space maps to 0.0, 0 dBFS maps to 1.0.
const DB_LINES: [f32; 7] = [0.0, -6.0, -12.0, -24.0, -36.0, -48.0, -60.0];

/// Labels under the bars. A 20 px bar has no room for "In3 FC", so the bars carry
/// the short form; the long names are the queue table's job, and [`IN_LABELS`] and
/// [`OUT_LABELS`] stay exported for anything that has the space.
#[cfg(test)]
const SHORT_LABELS: [&str; TOTAL] = ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "L", "R"];

/// Pick the dark or the light variant of a hand-picked colour.
///
/// Semantic colours (green/amber/red for level, red for an error) are chosen per
/// palette: the amber that reads well on `#000` is nearly invisible on paper white,
/// and the fix is a second value, not a blend.
pub fn tone(ui: &Ui, dark: Color32, light: Color32) -> Color32 {
    if ui.visuals().dark_mode { dark } else { light }
}

/// Colour for the state dot in the finished-file history.
///
/// Deliberately the same semantic ramp as [`rack_led_color`]: a red dot in the list and
/// a red bar on a card have to mean the same thing, or the two halves of the meter say
/// contradictory things about the same file.
pub fn status_dot(ui: &Ui, hot: bool, ok: bool) -> Color32 {
    if !ok {
        tone(
            ui,
            Color32::from_rgb(240, 110, 96),
            Color32::from_rgb(176, 26, 16),
        )
    } else if hot {
        tone(
            ui,
            Color32::from_rgb(222, 84, 66),
            Color32::from_rgb(188, 42, 28),
        )
    } else {
        tone(
            ui,
            Color32::from_rgb(96, 176, 92),
            Color32::from_rgb(30, 122, 60),
        )
    }
}

/// Parameter (0..=1) for a dBFS value, mirroring the plugin's mapping.
pub fn db_to_param(db: f32) -> f32 {
    // The inverse of what `param_to_db` prints; -60 dBFS is the floor.
    ((db + 60.0) / 60.0).clamp(0.0, 1.0)
}

/// How wide a bar is allowed to get. The per-track meters are the primary
/// reading, so they scale to 40 px before the gaps between them stop reading
/// as gaps; a window too narrow still shrinks them to fit.
pub const BAR_MAX: f32 = 40.0;
/// Gap between neighbouring bars in the same group when there is room to spare.
pub const GAP_MAX: f32 = 8.0;
/// Air between the input group and the output group. Enough to read as a split,
/// little enough that the pair is not left sitting on the far edge of the window.
pub const SPLIT: f32 = 22.0;
/// Room for the dB numbers, immediately left of the row rather than of the card —
/// the numbers belong to the meters, not to the border.
pub const SCALE_W: f32 = 30.0;

/// Where everything in a card goes. Separate from the drawing so the layout — the
/// part that can actually be wrong — is testable without a window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    /// The dB numbers' column.
    pub scale_w: f32,
    pub bar_w: f32,
    pub gap: f32,
    /// How many input bars this row carries: the legacy eight, or all 18
    /// renderer slots when the render order includes heights.
    pub in_count: usize,
    /// First input bar's left edge.
    pub in_x: f32,
    /// First output bar's left edge.
    pub out_x: f32,
    /// The line drawn between the two groups.
    pub split_x: f32,
    /// Where the bars start and end vertically.
    pub top: f32,
    pub bottom: f32,
    /// Below the bars.
    pub label_y: f32,
    /// Above the bars.
    pub group_y: f32,
    /// The row's own extent: the dB column plus both groups. The card is as wide as
    /// the window; the row is not, and everything drawn for the meters stays inside
    /// this instead of being stretched across the card.
    pub row_left: f32,
    pub row_right: f32,
}

/// Space the plain-text phase readout needs on the channel-label row, px. It
/// carries the caption and a signed value, no frame and no track.
const PHASE_TEXT_W: f32 = 62.0;
/// Gap between the last output lane and that readout, px.
const PHASE_TEXT_GAP: f32 = 12.0;

/// Test-only: put the row back in the centred layout R7 complained about.
/// `ABRAS_SABOTAGE_METER_CENTRED_ROW=1`.
fn centred_row_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_METER_CENTRED_ROW")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Test-only: draw the phase text even when it would land on the last channel
/// label. `ABRAS_SABOTAGE_PHASE_ALWAYS=1`.
fn phase_always_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_PHASE_ALWAYS").ok().as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Left edge of the plain-text phase readout: just right of the meter row, on
/// the same bottom row as the channel labels. `None` when the row already fills
/// the card, where any text would land on the last output label; the old framed
/// window had the same guard, it just spent the room on a border and a track.
fn phase_text_x(g: &Geometry, r: Rect) -> Option<f32> {
    let x = g.row_right + PHASE_TEXT_GAP;
    if phase_always_sabotage() || x + PHASE_TEXT_W <= r.right() - 8.0 {
        Some(x)
    } else {
        None
    }
}

impl Geometry {
    /// Lay `in_count` inputs and `OUT_CHANNELS` outputs out inside `r`: dB column,
    /// then the inputs, then a bounded split, then the two outputs — one row,
    /// starting at the card's left edge, with any slack kept to the right rather
    /// than split around the row. `in_count` is 8 for a bed render, 18 when the
    /// order carries WFX heights, and 22 when it carries a BS.2051 position.
    pub fn layout_slots(r: Rect, in_count: usize) -> Geometry {
        let pad = 6.0f32;
        let title_h = 17.0f32;
        let group_h = 13.0f32;
        let label_h = 13.0f32;
        let in_count = in_count.max(1);
        let inner = Rect::from_min_max(
            Pos2::new(r.left() + pad, r.top() + title_h),
            Pos2::new(r.right() - pad, r.bottom() - pad),
        );

        // What the row costs when there is room to spare.
        let roomy = SCALE_W
            + pad
            + in_count as f32 * BAR_MAX
            + (in_count as f32 - 1.0) * GAP_MAX
            + SPLIT
            + OUT_CHANNELS as f32 * BAR_MAX
            + (OUT_CHANNELS as f32 - 1.0) * GAP_MAX;
        let (bar_w, gap) = if inner.width() >= roomy {
            (BAR_MAX, GAP_MAX)
        } else {
            // Squeeze the bars rather than the split: a gap that closes up turns two
            // groups into anonymous bars, which is the one thing a 7.1 meter
            // must not become.
            let avail = (inner.width() - SCALE_W - pad - SPLIT).max(0.0);
            let pitch = avail / (in_count + OUT_CHANNELS) as f32;
            ((pitch * 0.82).max(3.0), (pitch * 0.18).max(1.0))
        };
        let top = inner.top() + group_h;
        let bottom = inner.bottom() - label_h;

        let in_w = in_count as f32 * bar_w + (in_count as f32 - 1.0) * gap;
        let out_w = OUT_CHANNELS as f32 * bar_w + (OUT_CHANNELS as f32 - 1.0) * gap;
        let row_w = SCALE_W + pad + in_w + SPLIT + out_w;
        // Left-aligned: the operator reads a meter row from the card's left edge
        // and wants the spare width on the right, where the status and the phase
        // readout live, not split into two empty gutters.
        let row_left = if centred_row_sabotage() {
            inner.left() + ((inner.width() - row_w) / 2.0).max(0.0)
        } else {
            inner.left()
        };
        let in_x = row_left + SCALE_W + pad;
        Geometry {
            scale_w: SCALE_W,
            bar_w,
            gap,
            in_count,
            in_x,
            out_x: in_x + in_w + SPLIT,
            split_x: in_x + in_w + SPLIT / 2.0,
            top,
            bottom,
            label_y: inner.bottom() - label_h + 3.0,
            group_y: inner.top() + 2.0,
            row_left,
            row_right: row_left + row_w,
        }
    }

    /// Left edge of bar `i` (`0..in_count` inputs, then the two outputs).
    pub fn bar_x(&self, i: usize) -> f32 {
        let (x0, j) = if i < self.in_count {
            (self.in_x, i)
        } else {
            (self.out_x, i - self.in_count)
        };
        x0 + j as f32 * (self.bar_w + self.gap)
    }

    pub fn bar(&self, i: usize) -> Rect {
        Rect::from_min_size(
            Pos2::new(self.bar_x(i), self.top),
            Vec2::new(self.bar_w, self.bar_height()),
        )
    }

    pub fn bar_height(&self) -> f32 {
        (self.bottom - self.top).max(1.0)
    }
}

/// One file's levels, in a bordered card with its name across the top.
pub struct Card<'a> {
    /// File name. The card is per file, so this is the only thing telling ten
    /// identical meters apart.
    pub title: &'a str,
    /// Right-aligned: rate, phase, or a result.
    pub status: &'a str,
    /// A finished file's card stays up, dimmed, so a peak can be read after the
    /// file is gone rather than being missed by a second.
    pub finished: bool,
    /// The file the queue and the finished list are pointing at right now, so the
    /// card and the row that name the same file light up together.
    pub selected: bool,
}

/// Draw one card across the space available. `slots` is the row list: the legacy
/// eight input slots for a bed render, or the core's full slot table
/// ([`abras_core::mask::Slot::ALL_18`], or `ALL_22` for a BS.2051 order) when
/// the order carries heights. Returns the card's response; a click is the
/// caller's "clear this file's peak-hold and select this file in the other
/// lists".
pub fn meter_card(
    ui: &mut Ui,
    meters: &Meters,
    levels: &[abras_core::meter::PpmFollower],
    slots: &[Slot],
    card: &Card,
    height: f32,
) -> egui::Response {
    let v = ui.visuals().clone();
    let want = Vec2::new(ui.available_width(), height);
    let (resp, painter) = ui.allocate_painter(want, Sense::click());
    let r = resp.rect;
    let g = Geometry::layout_slots(r, slots.len());

    let border = if card.selected {
        v.selection.stroke.color
    } else if card.finished {
        tone(ui, Color32::from_gray(58), Color32::from_gray(190))
    } else {
        v.window_stroke.color
    };
    let border_w = if card.selected { 2.0_f32 } else { 1.0 };
    // The border is what separates a card from the panel now that surfaces are flat
    // — in the pure-black palette the backdrop is identical behind every card. A
    // selected card wears a heavier border in the palette's selection colour.
    painter.rect_stroke(r, 6.0, Stroke::new(border_w, border), StrokeKind::Inside);

    let title_col = if card.finished {
        v.weak_text_color()
    } else {
        v.strong_text_color()
    };
    painter.text(
        Pos2::new(r.left() + 8.0, r.top() + 3.0),
        Align2::LEFT_TOP,
        card.title,
        FontId::proportional(if card.finished { 11.0 } else { 12.5 }),
        title_col,
    );
    if !card.status.is_empty() {
        painter.text(
            Pos2::new(r.right() - 8.0, r.top() + 4.0),
            Align2::RIGHT_TOP,
            card.status,
            FontId::proportional(10.5),
            v.weak_text_color(),
        );
    }

    // Group headings: the split the meters are read by.
    painter.text(
        Pos2::new(g.in_x, g.group_y),
        Align2::LEFT_TOP,
        "input",
        FontId::proportional(9.5),
        v.weak_text_color(),
    );
    painter.text(
        Pos2::new(g.out_x, g.group_y),
        Align2::LEFT_TOP,
        "output",
        FontId::proportional(9.5),
        v.weak_text_color(),
    );
    painter.line_segment(
        [
            Pos2::new(g.split_x, g.group_y),
            Pos2::new(g.split_x, r.bottom() - 5.0),
        ],
        Stroke::new(1.0_f32, v.widgets.noninteractive.bg_stroke.color),
    );

    let scale = Color32::from_gray(if v.dark_mode { 120 } else { 110 });

    // One grid across the whole row, split line and all: the two groups share a
    // scale, and drawing the grid in two pieces makes them look like two meters.
    let grid = Stroke::new(1.0_f32, v.widgets.noninteractive.bg_stroke.color);
    let grid_x0 = g.in_x - 4.0;
    let grid_x1 = g.row_right.max(grid_x0 + 1.0);
    for db in DB_LINES {
        let p = db_to_param(db);
        let y = g.bottom - p * g.bar_height();
        painter.line_segment([Pos2::new(grid_x0, y), Pos2::new(grid_x1, y)], grid);
        // 0 and -60 sit on the ends of the track, so their numbers are nudged in
        // rather than left half outside the card.
        let ty = y.clamp(g.top + 4.0, g.bottom - 4.0);
        painter.text(
            Pos2::new(g.row_left + g.scale_w - 4.0, ty),
            Align2::RIGHT_CENTER,
            format!("{db:.0}"),
            FontId::proportional(9.0),
            scale,
        );
    }

    // A follower for a slot the card has no state for yet: the floor, not a
    // made-up level. The real ones live in the card and outlive every frame.
    let idle = abras_core::meter::PpmFollower::new(abras_core::meter::PPM_FLOOR_DB);
    let mut capped = vec![false; g.in_count + OUT_CHANNELS];
    for i in 0..g.in_count + OUT_CHANNELS {
        let bar = g.bar(i);
        // The meter body takes the palette's deepest fill, which in the pure-black
        // mode is exactly #000: an unlit meter should cost nothing.
        painter.rect_filled(bar, 2.0, v.extreme_bg_color);

        // Input rows read the slot meter (heights included); the two outputs keep
        // the plugin's L/R meters. A bed render's eight rows land on the same
        // slots and show the same arithmetic as before the slot table widened.
        // The ballistic follower is keyed the same way: slot index for inputs,
        // then the two output meters after the slot range.
        let (peak, level, label) = if i < g.in_count {
            let slot = slots[i];
            (
                meters.slot_peak(slot.index()),
                levels.get(slot.index()).unwrap_or(&idle),
                slot.name(),
            )
        } else {
            let j = i - g.in_count;
            (
                meters.peak(IN_CHANNELS + j),
                levels.get(abras_core::dsp::SLOTS + j).unwrap_or(&idle),
                if j == 0 { "L" } else { "R" },
            )
        };
        // Segmented LEDs on the shared -36..+6 dBTP scale with an unlit
        // backdrop: red at the top is exactly the over region a DAC would clip,
        // and the hold tick floats independently of the decaying bar.
        led_bar(
            ui,
            &painter,
            bar,
            level.db() as f32,
            level.hold_db() as f32,
            0.0,
            LedPalette::Level,
        );

        // Slot names, not long forms: at 20 px a bar has no room for "In3 FC",
        // and the long names are in the queue table and the group headings.
        painter.text(
            Pos2::new(bar.left() + bar.width() / 2.0, g.label_y),
            Align2::CENTER_TOP,
            label,
            FontId::proportional(9.0),
            if card.finished {
                v.weak_text_color()
            } else {
                v.text_color()
            },
        );

        if peak >= 1.0 {
            // Clipping is worth stating in words, but not in a label: "CLIP" is wider
            // than the bar it belongs to and would land on its neighbour. So the bar
            // itself wears a red cap, and the group heading says that it happened.
            capped[i] = true;
            let cap = bar.height().min(4.0);
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(bar.left(), bar.top()),
                    Pos2::new(bar.right(), bar.top() + cap),
                ),
                2.0,
                tone(
                    ui,
                    Color32::from_rgb(240, 110, 96),
                    Color32::from_rgb(176, 26, 16),
                ),
            );
        }
    }

    // One warning per group, where there is room to read it.
    for (x, hit) in [
        (g.in_x, capped[..g.in_count].iter().any(|c| *c)),
        (g.out_x, capped[g.in_count..].iter().any(|c| *c)),
    ] {
        if hit {
            painter.text(
                Pos2::new(x + 30.0, g.group_y),
                Align2::LEFT_TOP,
                "clip",
                FontId::proportional(9.5),
                tone(
                    ui,
                    Color32::from_rgb(240, 110, 96),
                    Color32::from_rgb(176, 26, 16),
                ),
            );
        }
    }

    // Live EBU Tech 3205-E stereo phase correlation (-1 .. 0 .. +1), written as
    // plain text on the channel-label row at the right end of the meter row. The
    // old version was a second bordered window with its own track and ticks; the
    // operator asked for one row of text per track and the phase value on the
    // right of it instead.
    if let Some(corr_x0) = phase_text_x(&g, r) {
        let corr = meters.correlation().clamp(-1.0, 1.0);
        let corr_col = if corr < 0.0 {
            tone(
                ui,
                Color32::from_rgb(222, 84, 66),
                Color32::from_rgb(188, 42, 28),
            )
        } else if corr < 0.2 {
            tone(
                ui,
                Color32::from_rgb(216, 178, 58),
                Color32::from_rgb(168, 128, 14),
            )
        } else {
            tone(
                ui,
                Color32::from_rgb(96, 176, 92),
                Color32::from_rgb(30, 122, 60),
            )
        };
        painter.text(
            Pos2::new(corr_x0, g.label_y),
            Align2::LEFT_TOP,
            "phase",
            FontId::proportional(9.0),
            v.weak_text_color(),
        );
        painter.text(
            Pos2::new(corr_x0 + PHASE_TEXT_W, g.label_y),
            Align2::RIGHT_TOP,
            format!("{corr:+.2}"),
            FontId::monospace(9.0),
            if card.finished {
                v.weak_text_color()
            } else {
                corr_col
            },
        );
    }

    // The release curve lives in the meter, not here: a redraw is not a sample, so
    // decay is driven by the render thread. Clicking only clears the holds.
    resp
}

/// The meters' caption, which is also where the unit is named: nothing in the card
/// needs to spill outside its own border to explain itself.
pub fn caption(running: usize) -> String {
    format!(
        "dBFS, peak hold with the plugin's 300 ms fall · {} card(s) · click one to clear \
         its hold",
        running
    )
}

/// What the browser is being used to pick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Any file, including non-audio ones.
    AnyFile,
    /// Audio files only, by extension.
    AudioFile,
    /// A directory to write into, or a folder to queue.
    Dir,
}

/// A drive or mount point worth jumping to from the browser.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mount {
    pub path: PathBuf,
    /// What a person would call it: a volume name, a drive letter, `root`.
    pub label: String,
    /// Filesystem type, for the hover text. Empty where the OS does not say.
    pub fstype: String,
}

#[cfg(any(target_os = "linux", test))]
/// Filesystems that are plumbing rather than a place someone keeps music: kernel
/// interfaces, container and package overhead, and the loop mounts a desktop
/// accumulates by the hundred.
const SKIP_FS: [&str; 26] = [
    "proc",
    "sysfs",
    "devtmpfs",
    "devpts",
    "tmpfs",
    "cgroup",
    "cgroup2",
    "pstore",
    "securityfs",
    "debugfs",
    "tracefs",
    "configfs",
    "fusectl",
    "mqueue",
    "hugetlbfs",
    "bpf",
    "autofs",
    "binfmt_misc",
    "nsfs",
    "efivarfs",
    "ramfs",
    "selinuxfs",
    "rpc_pipefs",
    "nfsd",
    "overlay",
    "squashfs",
];

#[cfg(any(target_os = "linux", test))]
/// Prefixes of filesystem names that are plumbing. Checked separately because
/// `fuse.sshfs` is a real mount while `fuse.portal` is not, and both start `fuse.`.
const SKIP_FS_PREFIX: [&str; 3] = ["fuse.portal", "fuse.snapfuse", "fuse.gvfs"];

#[cfg(any(target_os = "linux", test))]
/// Mount points that are never interesting, whatever is under them.
const SKIP_UNDER: [&str; 9] = [
    "/snap/",
    "/var/lib/docker/",
    "/var/lib/snapd/",
    "/var/lib/flatpak/",
    "/proc/",
    "/sys/",
    "/boot/",
    "/tmp/",
    "/var/tmp/",
];

#[cfg(any(target_os = "linux", test))]
/// The same idea as [`SKIP_UNDER`], for the mount point itself rather than what hangs
/// under it. These are skipped by name and not by filesystem type because a machine is
/// free to format `/boot` as vfat and `/tmp` as ext4 — which is exactly when they stop
/// looking like plumbing and start looking like drives worth a button. A boot partition
/// holds kernels and an initramfs and a scratch filesystem is emptied before the next
/// login; neither holds a library, and typing the path still works if anyone disagrees.
const SKIP_POINTS: [&str; 3] = ["/boot", "/tmp", "/var/tmp"];

#[cfg(any(target_os = "linux", test))]
/// Where removable and network media turns up.
const MEDIA_PREFIX: [&str; 4] = ["/run/media/", "/media/", "/mnt/", "/Volumes/"];

#[cfg(any(target_os = "linux", test))]
/// Is this mount worth a button?
fn show_mount(fstype: &str, point: &str) -> bool {
    // Media first: a disc formatted as squashfs, or a stick mounted under a media
    // prefix, still deserves to be reachable. `squashfs` is only on the skip list
    // because of snap, and snap never mounts there.
    if MEDIA_PREFIX.iter().any(|p| point.starts_with(p)) {
        return true;
    }
    // A root shortcut is always useful — that is where a library on a single
    // partition lives.
    if point == "/" {
        return true;
    }
    if SKIP_POINTS.contains(&point) || SKIP_UNDER.iter().any(|p| point.starts_with(p)) {
        return false;
    }
    if SKIP_FS.contains(&fstype) {
        return false;
    }
    !SKIP_FS_PREFIX.iter().any(|p| fstype.starts_with(p))
}

#[cfg(any(target_os = "linux", test))]
/// `/proc/self/mountinfo` escapes a space as `\040`, a tab as `\011`, a newline as
/// `\012` and a backslash as `\134` — and a folder called `My Music` is common
/// enough in a media library that ignoring it would drop the mount that matters.
fn unescape_mount(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let mut code = String::new();
        for _ in 0..3 {
            match it.peek() {
                Some(d) if d.is_ascii_digit() => code.push(it.next().unwrap()),
                _ => break,
            }
        }
        match code.as_str() {
            "040" => out.push(' '),
            "011" => out.push('\t'),
            "012" => out.push('\n'),
            "134" => out.push('\\'),
            other => {
                out.push('\\');
                out.push_str(other);
            }
        }
    }
    out
}

#[cfg(any(target_os = "linux", test))]
/// What a person would call this mount: the volume name for media, `root` for `/`,
/// otherwise the last path component.
fn mount_label(point: &str) -> String {
    if point == "/" {
        return "root".to_string();
    }
    match point.rsplit('/').find(|s| !s.is_empty()) {
        Some(t) => t.to_string(),
        None => point.to_string(),
    }
}

#[cfg(any(target_os = "linux", test))]
/// Pick the interesting mounts out of `/proc/self/mountinfo` text. `exists` says
/// whether a mount point is currently reachable — a stale entry (an unmounted stick
/// the kernel still lists) would open an empty folder.
///
/// Split from [`mounts`] so the parsing is testable without a machine to mount
/// things on.
pub fn parse_mountinfo_with(text: &str, exists: impl Fn(&Path) -> bool) -> Vec<Mount> {
    let mut out: Vec<Mount> = Vec::new();
    for line in text.lines() {
        // id parent maj:min root mount-point opts [tag:…]* - fstype source superopts
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 7 {
            continue;
        }
        let point = unescape_mount(f[4]);
        // The optional fields end at a bare "-"; the two after it identify the
        // filesystem.
        let Some(sep) = f[6..].iter().position(|x| *x == "-") else {
            continue;
        };
        let rest = &f[6 + sep + 1..];
        if rest.len() < 2 {
            continue;
        }
        let (fstype, source) = (rest[0], rest[1]);
        if !show_mount(fstype, &point) || !exists(Path::new(&point)) {
            continue;
        }
        let label = if fstype == "cifs" || fstype == "smb3" || fstype.ends_with("sshfs") {
            // A network share is identified by where it comes from, not by where it
            // happened to land.
            format!(
                "{} · {}",
                mount_label(&point),
                source.rsplit('/').next().unwrap_or(source)
            )
        } else {
            mount_label(&point)
        };
        let path = PathBuf::from(&point);
        if !out.iter().any(|m| m.path == path) {
            out.push(Mount {
                path,
                label,
                fstype: fstype.to_string(),
            });
        }
    }
    // Volume names sort better than device paths, and a stable order matters more
    // than a clever one: buttons that move between clicks are unreadable.
    out.sort_by_key(|m| m.label.to_lowercase());
    out
}

/// The machine's own mounts. Empty on a system that reports none, which the browser
/// treats as "no buttons" rather than as an error.
#[cfg(target_os = "linux")]
pub fn mounts() -> Vec<Mount> {
    match std::fs::read_to_string("/proc/self/mountinfo") {
        Ok(t) => parse_mountinfo_with(&t, |p| p.is_dir()),
        Err(_) => vec![Mount {
            path: PathBuf::from("/"),
            label: "root".to_string(),
            fstype: String::new(),
        }],
    }
}

#[cfg(target_os = "windows")]
pub fn mounts() -> Vec<Mount> {
    // Every letter the shell answers for. The real volume label needs
    // GetVolumeInformationW, which is not worth a Windows-only dependency for a
    // button caption — the letter is what a Windows user types anyway.
    ('A'..='Z')
        .filter_map(|c| {
            let p = PathBuf::from(format!("{c}:\\"));
            p.exists().then(|| Mount {
                path: p,
                label: format!("{c}:"),
                fstype: String::new(),
            })
        })
        .collect()
}

#[cfg(target_os = "macos")]
pub fn mounts() -> Vec<Mount> {
    let mut out = vec![Mount {
        path: PathBuf::from("/"),
        label: "root".to_string(),
        fstype: String::new(),
    }];
    if let Ok(rd) = std::fs::read_dir("/Volumes") {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.push(Mount {
                    label: p
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| "/Volumes".to_string()),
                    path: p,
                    fstype: String::new(),
                });
            }
        }
    }
    out
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
pub fn mounts() -> Vec<Mount> {
    Vec::new()
}

/// What one click on the entry list means, decided with the modifier state and
/// applied by the caller after the list is drawn.
#[derive(Default)]
struct Click {
    /// A folder to open.
    enter: Option<PathBuf>,
    /// Paths to hand back immediately (a double-click on a file).
    confirm: Option<Vec<PathBuf>>,
    /// Index to add to, or take out of, the selection.
    toggle: Option<usize>,
    /// Index to extend the selection to, from the anchor.
    range: Option<usize>,
}

/// A small in-app browser: current path, entry list, selection.
/// What the picker orders a folder by.
///
/// Dates, because a library grows at the end: someone looking for the file they ripped
/// yesterday should not have to scroll past a decade of names to find it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sort {
    #[default]
    Name,
    Modified,
    Created,
}

impl Sort {
    pub const ALL: [Sort; 3] = [Sort::Name, Sort::Modified, Sort::Created];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Sort::Name => "name",
            Sort::Modified => "modified",
            Sort::Created => "created",
        }
    }
}

/// One folder entry, with the dates the sort needs kept beside it.
///
/// Cached because the picker redraws every frame and a folder of a thousand files should
/// not be stat'd a thousand times a second to answer "which of these is newest".
#[derive(Clone, Debug)]
struct Entry {
    path: PathBuf,
    /// Lowercased file name, for the tie-break. Precomputed because a comparator runs it
    /// on every compare and `to_lowercase()` allocates each time.
    fold: String,
    is_dir: bool,
    modified: Option<std::time::SystemTime>,
    created: Option<std::time::SystemTime>,
}

#[derive(Clone, Debug)]
pub struct Browser {
    pub path: PathBuf,
    /// The path as edited. egui's text widget binds to `String`, and a `PathBuf`
    /// cannot be handed to it directly, so the two are synced on edit and on "go".
    path_text: String,
    /// Everything selected right now. More than one is the normal case when adding to
    /// a queue, which is why this is a list rather than an `Option`.
    pub picked: Vec<PathBuf>,
    /// The entry a shift-click extends from.
    anchor: Option<usize>,
    /// Drives and mount points, read once and refreshed on request.
    mounts: Vec<Mount>,
    pub mode: Mode,
    pub filter_audio: bool,
    /// Set when a chosen path is wrong, shown under the list.
    pub message: Option<String>,
    entries: Vec<PathBuf>,
    entries_for: PathBuf,
    entries_loaded: bool,
    entries_filter: bool,
    entries_mode: Mode,
    /// What the list is ordered by. Session state, like the path and "audio only": the
    /// panel keeps no settings file, so there is nothing to persist this into.
    pub sort: Sort,
    listing: Vec<Entry>,
    /// The order `entries` is actually in, so a sort change reorders without a re-read.
    sorted_with: Option<Sort>,
}

impl Default for Browser {
    fn default() -> Self {
        Self {
            // Home is where a music library usually starts.
            path: dirs_home(),
            path_text: String::new(),
            picked: Vec::new(),
            anchor: None,
            mounts: Vec::new(),
            mode: Mode::AudioFile,
            filter_audio: true,
            message: None,
            entries: Vec::new(),
            entries_for: PathBuf::new(),
            entries_loaded: false,
            entries_filter: true,
            entries_mode: Mode::AudioFile,
            sort: Sort::default(),
            listing: Vec::new(),
            sorted_with: None,
        }
    }
}

fn dirs_home() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

impl Browser {
    fn refresh(&mut self) {
        if self.entries_loaded
            && self.entries_for == self.path
            && self.entries_filter == self.filter_audio
            && self.entries_mode == self.mode
        {
            return;
        }
        // Only sync the address bar when navigating to a new folder (or on first load)
        // so user typing/pasting into the path bar is never overwritten mid-edit.
        if self.entries_for != self.path || !self.entries_loaded {
            self.path_text = self.path.display().to_string();
        }
        self.entries.clear();
        self.entries_for = self.path.clone();
        self.entries_loaded = true;
        self.entries_filter = self.filter_audio;
        self.entries_mode = self.mode;
        let read = std::fs::read_dir(&self.path);
        let Ok(rd) = read else {
            self.message = Some(format!("cannot read {}", self.path.display()));
            // The rows belonged to the folder that was on screen before this one.
            // `entries` was cleared above, so a stale row number would index an
            // empty vector; dropping the listing keeps both views the same length.
            self.listing.clear();
            self.sorted_with = None;
            self.anchor = None;
            return;
        };
        self.message = None;
        let mut dirs: Vec<Entry> = Vec::new();
        let mut files: Vec<Entry> = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            // One stat per entry, reused for the folder test and for both dates. Sorting
            // by name alone never needed the clock; this does, so the metadata is taken
            // once instead of once per question.
            let md = e.metadata().ok();
            let is_dir = md.as_ref().is_some_and(|m| m.is_dir());
            let Some(name) = p.file_name().map(|n| n.to_string_lossy().to_string()) else {
                continue;
            };
            if is_dir {
                // Skip the noisy hidden and special entries; a library tree has
                // enough of them, and `..` has its own button. Files are not skipped
                // for starting with a dot, which is how they have always behaved here.
                if name == ".." || name == "." || name.starts_with('.') {
                    continue;
                }
            }
            let entry = Entry {
                fold: name.to_lowercase(),
                modified: md.as_ref().and_then(|m| m.modified().ok()),

                // Birth time is the one the filesystem may refuse: it is absent on
                // anything without a crtime, and on those the picker says so instead of
                // showing a column of identical values.
                created: md.as_ref().and_then(|m| m.created().ok()),
                path: p,
                is_dir,
            };
            if is_dir {
                dirs.push(entry);
            } else if self.filter_audio && self.mode != Mode::Dir {
                if batch::looks_like_audio(&entry.path) {
                    files.push(entry);
                }
            } else {
                files.push(entry);
            }
        }
        dirs.extend(files);
        self.listing = dirs;
        self.resort();
    }

    /// Reorder the cached listing into `entries`, the order the list actually draws.
    fn resort(&mut self) {
        let sort = self.sort;
        let mut list = std::mem::take(&mut self.listing);
        list.sort_by(|a, b| {
            // Folders first, whatever the key. This list is also how somebody walks a
            // tree, and a folder that drifts into the middle of a date order is a folder
            // they walk past on the way to the file they came for.
            b.is_dir
                .cmp(&a.is_dir)
                // Newest first: comparing the *other* entry's key is what reverses it.
                // A missing date compares below every real one, so an entry the
                // filesystem would not date lands at the end rather than posing as
                // ancient — which matters because "no date" is a fact about the
                // filesystem, not about the file.
                .then_with(|| match sort {
                    Sort::Name => std::cmp::Ordering::Equal,
                    Sort::Modified => b.modified.cmp(&a.modified),
                    Sort::Created => b.created.or(b.modified).cmp(&a.created.or(a.modified)),
                })
                // And a name to tie-break, so the order of two files written in the same
                // second is the same on two renders of the same folder.
                .then_with(|| a.fold.cmp(&b.fold))
        });
        self.entries = list.iter().map(|e| e.path.clone()).collect();
        self.listing = list;
        self.anchor = None;
        self.sorted_with = Some(sort);
    }

    /// Draw the browser. `on_pick` receives the confirmed paths — one on a
    /// double-click, the whole selection when the button is pressed — and the caller
    /// decides what they mean.
    pub fn ui(&mut self, ui: &mut egui::Ui, mut on_pick: impl FnMut(Vec<PathBuf>)) {
        self.refresh();
        if self.sorted_with != Some(self.sort) {
            self.resort();
        }
        if self.mounts.is_empty() {
            self.mounts = mounts();
        }
        self.drive_bar(ui);
        if self.sort == Sort::Created && !self.listing.iter().any(|e| e.created.is_some()) {
            // Better than a column of the same date: this filesystem has no birth time
            // to show, and "created" is quietly answering with "modified".
            ui.weak("nothing in this folder reports a creation time — showing the modified date");
        }
        if self.path_bar(ui) {
            let want = clean_pasted_path(&self.path_text);
            if want.is_dir() {
                self.message = None;
                self.goto(want);
            } else if want.is_file() {
                self.message = None;
                if let Some(parent) = want.parent() {
                    let parent = parent.to_path_buf();
                    self.goto(parent);
                }
                self.picked = vec![want];
            } else {
                self.message = Some(format!("{} does not exist", want.display()));
            }
        }

        // Modifiers are read once, outside the list: reading them per row could see
        // them change halfway through one repaint, which is how a ctrl-drag ends up
        // half-applied.
        let mods = ui.input(|i| i.modifiers);
        let click = self.entry_list(ui, mods.command || mods.ctrl, mods.shift);

        if let Some(idx) = click.toggle {
            let p = self.entries[idx].clone();
            self.anchor = Some(idx);
            match self.picked.iter().position(|s| *s == p) {
                // Ctrl-clicking something already selected takes it out, which is what
                // makes a mis-click recoverable.
                Some(i) => {
                    self.picked.remove(i);
                }
                None => self.picked.push(p),
            }
        }
        if let Some(idx) = click.range {
            let from = self.anchor.unwrap_or(idx);
            let (a, b) = if from <= idx {
                (from, idx)
            } else {
                (idx, from)
            };
            let mut got: Vec<PathBuf> = Vec::new();
            for p in &self.entries[a..=b] {
                // Folders are skipped: they cannot go in the queue, and a range that
                // appeared to select one would look like it worked and then drop it.
                if !p.is_dir() {
                    got.push(p.clone());
                }
            }
            if !got.is_empty() {
                self.picked = got;
            }
        }

        // A button press wins over a double-click recorded in the same frame only when
        // both happened, which cannot really occur; either way the list is the answer.
        let confirm = self.confirm_bar(ui).or(click.confirm);
        ui.weak(
            "click selects · ctrl adds or removes · shift takes the range · double-click \
             confirms · a folder opens on click",
        );

        if let Some(v) = confirm {
            self.message = None;
            on_pick(v);
        }
        if let Some(p) = click.enter {
            self.goto(p);
        }
        if let Some(m) = &self.message {
            ui.colored_label(Color32::from_rgb(226, 140, 90), m.clone());
        }
    }

    /// Drives and volumes, plus the two shortcuts that always make sense.
    ///
    /// This sits above everything else because reaching a USB stick should not require
    /// knowing that it mounted under `/run/media/<user>/`, let alone typing that.
    fn drive_bar(&mut self, ui: &mut egui::Ui) {
        let mut again = false;
        ui.horizontal_wrapped(|ui| {
            if ui
                .small_button("⌂ home")
                .on_hover_text("home folder")
                .clicked()
            {
                let h = dirs_home();
                self.goto(h);
            }
            if ui
                .small_button("⬆ up")
                .on_hover_text("one folder up")
                .clicked()
                && let Some(p) = self.path.parent()
            {
                let p = p.to_path_buf();
                self.goto(p);
            }
            if ui
                .small_button("↻ drives")
                .on_hover_text("re-read the mounted drives and volumes")
                .clicked()
            {
                again = true;
            }
            ui.separator();
            // Cloned: the loop writes `self.path` while reading the list.
            for m in self.mounts.clone() {
                let here = m.path == self.path;
                let hover = if m.fstype.is_empty() {
                    m.path.display().to_string()
                } else {
                    format!("{} · {}", m.path.display(), m.fstype)
                };
                if ui
                    .add(egui::SelectableLabel::new(here, format!("⛁ {}", m.label)))
                    .on_hover_text(hover)
                    .clicked()
                {
                    self.goto(m.path);
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let before = self.sort;
                let cb = egui::ComboBox::from_id_salt("browser-sort")
                    .selected_text(format!("sort: {}", self.sort.label()))
                    .show_ui(ui, |ui| {
                        for s in Sort::ALL {
                            ui.selectable_value(&mut self.sort, s, s.label());
                        }
                    });
                cb.response.on_hover_text(
                    "Newest first, folders first, ties broken by name. \"created\" is the \
                     birth time where the filesystem records it; where it does not, the \
                     modified date is used and the picker says so above the list.",
                );
                if before != self.sort {
                    self.resort();
                }
                ui.checkbox(&mut self.filter_audio, "audio only");
            });
        });
        if again {
            self.mounts = mounts();
        }
    }

    /// The editable, pasteable path bar. Returns true when Enter or "go" was pressed.
    fn path_bar(&mut self, ui: &mut egui::Ui) -> bool {
        let mut go = false;
        ui.horizontal(|ui| {
            let resp = ui.add_sized(
                [ui.available_width() - 60.0, 0.0],
                egui::TextEdit::singleline(&mut self.path_text)
                    .font(FontId::monospace(11.0))
                    .hint_text("paste a folder or file path and press Enter…"),
            );
            if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                go = true;
            }
            if ui.button("go").clicked() {
                go = true;
            }
        });
        go
    }

    /// The entry list. Returns what the click on it means; the selection itself is
    /// applied by the caller, because the list borrows `self.entries`.
    fn entry_list(&mut self, ui: &mut egui::Ui, adding: bool, ranging: bool) -> Click {
        let mut click = Click::default();
        egui::ScrollArea::vertical()
            .auto_shrink([false, true])
            .max_height(280.0)
            .show(ui, |ui| {
                for (idx, entry) in self.listing.iter().enumerate() {
                    let p = &entry.path;
                    let is_dir = entry.is_dir;
                    let name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| p.display().to_string());
                    let is_sel = self.picked.iter().any(|s| s == p);
                    let icon = if is_dir { "🗀" } else { "·" };
                    let resp = ui
                        .selectable_label(is_sel, format!("{icon} {name}"))
                        .on_hover_text(p.display().to_string());
                    if resp.clicked() {
                        if is_dir {
                            // A folder is opened, not selected: the queue takes files,
                            // and a folder is added with the main window's own button.
                            click.enter = Some(p.clone());
                        } else if ranging {
                            click.range = Some(idx);
                        } else if adding {
                            click.toggle = Some(idx);
                        } else {
                            self.picked = vec![p.clone()];
                            self.anchor = Some(idx);
                        }
                    }
                    if resp.double_clicked() {
                        if is_dir {
                            click.enter = Some(p.clone());
                        } else {
                            self.picked = vec![p.clone()];
                            self.anchor = Some(idx);
                            click.confirm = Some(self.picked.clone());
                        }
                    }
                }
                if self.entries.is_empty() {
                    ui.weak("(empty)");
                }
            });
        click
    }

    /// The button that commits the selection. `Mode::Dir` commits the folder being
    /// looked at, which is what "write outputs to" is asking for.
    fn confirm_bar(&mut self, ui: &mut egui::Ui) -> Option<Vec<PathBuf>> {
        let title = match self.mode {
            Mode::AnyFile => "file",
            Mode::AudioFile => "audio file",
            Mode::Dir => "folder",
        };
        let mut out = None;
        ui.horizontal(|ui| {
            let n = self.picked.len();
            let can = match self.mode {
                Mode::Dir => self.path.is_dir(),
                _ => n > 0,
            };
            let label = match self.mode {
                Mode::Dir => format!("choose {title}"),
                _ if n > 1 => format!("choose {n} files"),
                _ => format!("choose {title}"),
            };
            if ui.add_enabled(can, egui::Button::new(label)).clicked() {
                out = Some(match self.mode {
                    Mode::Dir => vec![self.path.clone()],
                    _ => self.picked.clone(),
                });
            }
            if n > 0 {
                // Said out loud, so a shift-drag can be checked before committing.
                ui.weak(format!("{n} selected"));
            }
        });
        out
    }

    /// Move to another folder, dropping the entries cache and the selection anchor:
    /// a range from the previous folder has no meaning here.
    fn goto(&mut self, p: PathBuf) {
        self.path = p;
        self.entries.clear();
        self.entries_for = PathBuf::new();
        self.entries_loaded = false;
        self.anchor = None;
        self.refresh();
    }

    /// Show a path as already selected, e.g. the IR currently configured.
    pub fn set_single(&mut self, p: Option<PathBuf>) {
        self.picked = p.into_iter().collect();
        self.anchor = None;
    }
}

/// A short path with the middle elided, so a deep library tree does not push the
/// whole layout sideways.
pub fn short_path(p: &Path, max: usize) -> String {
    let s = p.display().to_string();
    // Chars, not bytes: a path with a non-ASCII name is routine in a music library,
    // and byte slicing would panic on a codepoint boundary.
    let chars: Vec<char> = s.chars().collect();
    if chars.len() <= max || max < 4 {
        return s;
    }
    // Elide the middle. The tail gets the larger share because the tail is what
    // identifies a file — its name and its extension.
    let budget = max - 1;
    let tail_n = (budget * 2).div_ceil(3);
    let head_n = budget - tail_n;
    let head: String = chars[..head_n].iter().collect();
    let tail: String = chars[chars.len() - tail_n..].iter().collect();
    format!("{head}…{tail}")
}

/// Normalize a user-pasted filesystem path: trims whitespace and strips matching
/// surrounding single or double quotes (e.g. Windows Explorer "Copy as path" or
/// shell-quoted Linux paths).
pub fn clean_pasted_path(raw: &str) -> PathBuf {
    let t = raw.trim();
    let stripped = if (t.starts_with('"') && t.ends_with('"') && t.len() >= 2)
        || (t.starts_with('\'') && t.ends_with('\'') && t.len() >= 2)
    {
        &t[1..t.len() - 1]
    } else {
        t
    };
    PathBuf::from(stripped.trim())
}

/// Interactive 2D binaural soundfield radar visualization.
///
/// Visualizes the active 7.1 speaker geometry, frontal stage width arc,
/// center dialogue focus beam, surround/rear immersion envelope, dry studio
/// lateral externalization reflections, and optional live input channel activity.
/// When `show_heights` is set (the render order carries above-horizon channels),
/// the six top positions `TFL TFC TFR TBL TBC TBR` are drawn on an inner ring.
pub fn soundfield_radar(
    ui: &mut Ui,
    cfg: &PlusCfg,
    live_slots: Option<[f32; abras_core::dsp::SLOTS]>,
    show_heights: bool,
    size: f32,
) {
    let (rect, _resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    let p = ui.painter_at(rect);
    let dark = ui.visuals().dark_mode;

    let bg = if dark {
        Color32::from_rgb(13, 16, 22)
    } else {
        Color32::from_rgb(241, 244, 248)
    };
    let ring_col = if dark {
        Color32::from_rgba_unmultiplied(120, 145, 180, 38)
    } else {
        Color32::from_rgba_unmultiplied(60, 80, 110, 44)
    };
    let axis_col = if dark {
        Color32::from_rgba_unmultiplied(120, 145, 180, 26)
    } else {
        Color32::from_rgba_unmultiplied(60, 80, 110, 32)
    };
    let text_col = if dark {
        Color32::from_rgb(198, 210, 226)
    } else {
        Color32::from_rgb(38, 48, 62)
    };
    let muted_col = if dark {
        Color32::from_rgb(122, 136, 156)
    } else {
        Color32::from_rgb(104, 118, 136)
    };

    let accent_front = Color32::from_rgb(76, 194, 232);
    let accent_center = Color32::from_rgb(112, 228, 178);
    let accent_surr = Color32::from_rgb(142, 146, 245);
    let accent_room = Color32::from_rgb(240, 182, 92);

    p.rect_filled(rect, 8.0, bg);
    p.rect_stroke(
        rect,
        8.0,
        Stroke::new(1.0_f32, ring_col),
        StrokeKind::Inside,
    );

    let c = rect.center();
    let r_max = size * 0.42;

    // Helper: azimuth in degrees (`0°` = front/top, `+` = left/CCW, `-` = right/CW) -> screen Pos2.
    let polar = |az_deg: f32, r_norm: f32| -> Pos2 {
        let rad = az_deg.to_radians();
        let rr = r_norm * r_max;
        Pos2::new(c.x - rr * rad.sin(), c.y - rr * rad.cos())
    };

    // 1. Concentric reference rings + radial axes.
    for frac in [0.34_f32, 0.67, 1.0] {
        p.circle_stroke(c, r_max * frac, Stroke::new(1.0_f32, ring_col));
    }
    for az in [0.0_f32, 90.0, 180.0, -90.0] {
        p.line_segment([c, polar(az, 1.0)], Stroke::new(1.0_f32, axis_col));
    }

    // 2. Dry ITU-BS.1116 studio lateral reflection envelope (reacts live to `externalize`).
    if cfg.externalize > 0.01 {
        let ext = cfg.externalize as f32;
        let halo_alpha = (28.0 + 70.0 * ext) as u8;
        let halo_r = 0.80 + 0.22 * ext;
        for sign in [-1.0_f32, 1.0] {
            let mut pts = Vec::with_capacity(18);
            for i in 0..=16 {
                let t = i as f32 / 16.0;
                let az = sign * (48.0 + 78.0 * t);
                pts.push(polar(az, halo_r));
            }
            p.add(Shape::line(
                pts,
                Stroke::new(
                    2.0 + 2.5 * ext,
                    Color32::from_rgba_unmultiplied(
                        accent_room.r(),
                        accent_room.g(),
                        accent_room.b(),
                        halo_alpha,
                    ),
                ),
            ));
        }
    }

    // 3. Frontal stage arc (reacts to `width`: `±30° * width`).
    let fl_az = (30.0 * cfg.width as f32).clamp(15.0, 65.0);
    {
        let mut pts = Vec::with_capacity(28);
        for i in 0..=24 {
            let t = i as f32 / 24.0;
            let az = fl_az - 2.0 * fl_az * t;
            pts.push(polar(az, 0.78));
        }
        p.add(Shape::line(
            pts,
            Stroke::new(
                3.0_f32,
                Color32::from_rgba_unmultiplied(
                    accent_front.r(),
                    accent_front.g(),
                    accent_front.b(),
                    165,
                ),
            ),
        ));
    }

    // 4. Center dialogue focus beam (narrows & sharpens as `center_focus` rises).
    {
        let focus = cfg.center_focus as f32;
        let half_beam = 22.0 - 15.0 * focus; // 22° wide when 0.0 -> 7° tight when 1.0
        let beam_r = 0.74 + 0.10 * focus;
        let mut poly = Vec::with_capacity(16);
        poly.push(c);
        for i in 0..=12 {
            let t = i as f32 / 12.0;
            let az = half_beam - 2.0 * half_beam * t;
            poly.push(polar(az, beam_r));
        }
        p.add(Shape::convex_polygon(
            poly,
            Color32::from_rgba_unmultiplied(
                accent_center.r(),
                accent_center.g(),
                accent_center.b(),
                (26.0 + 44.0 * focus) as u8,
            ),
            Stroke::NONE,
        ));
    }

    // 5. Surround & rear immersion arc (`SL -> BL -> BR -> SR`, reacts to `surround_depth`).
    {
        let depth = cfg.surround_depth as f32;
        let sr_r = (0.66 + 0.16 * depth).clamp(0.68, 0.90);
        let mut pts = Vec::with_capacity(34);
        for i in 0..=32 {
            let t = i as f32 / 32.0;
            let az = 100.0 + 160.0 * t; // 100° -> 180° -> 260° (-100°)
            pts.push(polar(az, sr_r));
        }
        p.add(Shape::line(
            pts,
            Stroke::new(
                2.0 + 1.5 * depth,
                Color32::from_rgba_unmultiplied(
                    accent_surr.r(),
                    accent_surr.g(),
                    accent_surr.b(),
                    (75.0 + 75.0 * depth.min(1.5) / 1.5) as u8,
                ),
            ),
        ));
    }

    // 6. Listener head silhouette at center.
    let head_r = size * 0.072;
    p.circle_filled(
        c,
        head_r,
        if dark {
            Color32::from_rgb(32, 39, 50)
        } else {
            Color32::from_rgb(208, 216, 228)
        },
    );
    p.circle_stroke(c, head_r, Stroke::new(1.3_f32, text_col));
    // Nose pointer facing forward (up).
    let nose_tip = Pos2::new(c.x, c.y - head_r * 1.45);
    let nose_l = Pos2::new(c.x - head_r * 0.35, c.y - head_r * 0.92);
    let nose_r = Pos2::new(c.x + head_r * 0.35, c.y - head_r * 0.92);
    p.add(Shape::convex_polygon(
        vec![nose_tip, nose_l, nose_r],
        text_col,
        Stroke::NONE,
    ));
    // Ear capsules.
    for side in [-1.0_f32, 1.0] {
        p.circle_filled(
            Pos2::new(c.x + side * head_r * 1.06, c.y),
            head_r * 0.24,
            text_col,
        );
    }

    // 7. 7.1 speaker nodes (`FL, FR, FC, BL, BR, SL, SR`) + live meter activity rings.
    // The node index is the DSP slot, so a height render's meters line up with the
    // same array the card uses.
    let surr_r = (0.66 + 0.16 * cfg.surround_depth as f32).clamp(0.68, 0.90);
    let nodes: [(&str, f32, f32, usize, Color32); 7] = [
        ("FL", fl_az, 0.78, 0, accent_front),
        ("FR", -fl_az, 0.78, 1, accent_front),
        ("FC", 0.0, 0.80, 2, accent_center),
        ("BL", 142.5, surr_r, 4, accent_surr),
        ("BR", -142.5, surr_r, 5, accent_surr),
        ("SL", 100.0, surr_r, 9, accent_surr),
        ("SR", -100.0, surr_r, 10, accent_surr),
    ];

    for (label, az, r_norm, slot_idx, col) in nodes {
        let pos = polar(az, r_norm);
        let energy = live_slots.map(|m| m[slot_idx]).unwrap_or(0.0);
        if energy > 0.02 {
            p.circle_filled(
                pos,
                5.0 + 10.0 * energy,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), (95.0 * energy) as u8),
            );
        }
        p.circle_filled(pos, 4.5, col);
        let lbl_pos = polar(az, (r_norm + 0.14).min(1.06));
        p.text(
            lbl_pos,
            Align2::CENTER_CENTER,
            label,
            FontId::monospace(9.5),
            text_col,
        );
    }

    // 7b. Six above-horizon nodes, drawn on an inner ring only when the render
    // order actually carries heights (a bed render keeps the exact legacy view).
    if show_heights {
        p.circle_stroke(c, r_max * 0.46, Stroke::new(1.0_f32, ring_col));
        let accent_height = Color32::from_rgb(120, 205, 235);
        // Azimuths follow the bed nodes; the six top slots are 12..=17.
        let tops: [(&str, f32, usize); 6] = [
            ("TFL", 45.0, 12),
            ("TFC", 0.0, 13),
            ("TFR", -45.0, 14),
            ("TBL", 135.0, 15),
            ("TBC", 180.0, 16),
            ("TBR", -135.0, 17),
        ];
        for (label, az, slot_idx) in tops {
            let pos = polar(az, 0.46);
            let energy = live_slots.map(|m| m[slot_idx]).unwrap_or(0.0);
            if energy > 0.02 {
                p.circle_filled(
                    pos,
                    4.5 + 9.0 * energy,
                    Color32::from_rgba_unmultiplied(
                        accent_height.r(),
                        accent_height.g(),
                        accent_height.b(),
                        (95.0 * energy) as u8,
                    ),
                );
            }
            p.circle_filled(pos, 4.0, accent_height);
            p.text(
                polar(az, 0.60),
                Align2::CENTER_CENTER,
                label,
                FontId::monospace(9.0),
                accent_height,
            );
        }
    }

    // 8. Corner badges: mode + LFE indicator.
    let badge = format!("Plus {}", cfg.profile.display_name().to_uppercase());
    p.text(
        rect.left_top() + Vec2::new(8.0, 7.0),
        Align2::LEFT_TOP,
        badge,
        FontId::monospace(10.0),
        accent_front,
    );
    let lfe_energy = live_slots.map(|m| m[3]).unwrap_or(0.0);
    let lfe_text = match (cfg.lfe_gain_db.abs() > 0.05, cfg.lfe_lpf) {
        (true, true) => format!("LFE {:+.1}dB 120Hz", cfg.lfe_gain_db),
        (true, false) => format!("LFE {:+.1}dB", cfg.lfe_gain_db),
        (false, true) => "LFE 120Hz".to_string(),
        (false, false) => "LFE".to_string(),
    };
    p.text(
        rect.right_bottom() - Vec2::new(8.0, 7.0),
        Align2::RIGHT_BOTTOM,
        &lfe_text,
        FontId::monospace(9.5),
        if lfe_energy > 0.05 {
            accent_room
        } else {
            muted_col
        },
    );
}

/// One line in a [`log_frequency_plot`].
pub struct PlotSeries<'a> {
    pub label: &'a str,
    pub color: Color32,
    /// `(frequency_hz, value)` pairs, ascending in frequency.
    pub points: Vec<(f32, f32)>,
    /// Wash the area between the curve and the bottom axis.
    pub fill: bool,
}

/// Log-spaced frequencies across the plotted 20 Hz – 20 kHz span.
pub fn log_frequencies(points: usize) -> Vec<f32> {
    let n = points.max(2);
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            20.0 * 1_000.0_f64.powf(t)
        })
        .map(|f| f as f32)
        .collect()
}

/// Shared renderer for the log-frequency and linear plots.
#[allow(clippy::too_many_arguments)]
fn curve_plot(
    ui: &mut Ui,
    x_min: f32,
    x_max: f32,
    log_x: bool,
    y_min: f32,
    y_max: f32,
    x_suffix: &str,
    y_suffix: &str,
    series: &[PlotSeries<'_>],
    height: f32,
) {
    let (rect, _response) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    if rect.width() < 60.0 || rect.height() < 40.0 {
        return;
    }
    let p = ui.painter_at(rect);
    let visuals = ui.visuals();
    let bg = visuals.extreme_bg_color;
    let text_col = visuals.text_color().gamma_multiply(0.85);
    let grid_col = visuals.weak_text_color().gamma_multiply(0.28);
    let axis_col = visuals.weak_text_color().gamma_multiply(0.45);

    p.rect_filled(rect, 5.0, bg);
    p.rect_stroke(
        rect,
        5.0,
        Stroke::new(1.0_f32, grid_col),
        StrokeKind::Inside,
    );

    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + 40.0, rect.top() + 6.0),
        Pos2::new(rect.right() - 6.0, rect.bottom() - 14.0),
    );
    if inner.width() <= 4.0 || inner.height() <= 4.0 {
        return;
    }
    let x_span = x_max - x_min;
    if !(x_span.is_finite() && x_span > 0.0) {
        return;
    }
    let x_of = |x: f32| {
        let t = if log_x {
            (x.max(x_min) / x_min).ln() / (x_max / x_min).ln()
        } else {
            (x - x_min) / x_span
        };
        inner.left() + t.clamp(0.0, 1.0) * inner.width()
    };
    let y_of =
        |v: f32| inner.bottom() - ((v - y_min) / (y_max - y_min)).clamp(0.0, 1.0) * inner.height();

    let x_ticks: Vec<(f32, String)> = if log_x {
        [
            (20.0_f32, "20"),
            (50.0, ""),
            (100.0, "100"),
            (200.0, ""),
            (500.0, ""),
            (1_000.0, "1k"),
            (2_000.0, ""),
            (5_000.0, ""),
            (10_000.0, "10k"),
            (20_000.0, "20k"),
        ]
        .into_iter()
        .map(|(f, label)| (f, label.to_string()))
        .collect()
    } else {
        let decimals = if x_span <= 2.0 { 2 } else { 0 };
        (0..=4)
            .map(|i| {
                let v = x_min + i as f32 / 4.0 * x_span;
                (v, format!("{v:.decimals$}"))
            })
            .collect()
    };
    for (x, label) in x_ticks {
        let px = x_of(x);
        p.line_segment(
            [Pos2::new(px, inner.top()), Pos2::new(px, inner.bottom())],
            Stroke::new(1.0_f32, axis_col),
        );
        if !label.is_empty() {
            p.text(
                Pos2::new(px, inner.bottom() + 2.0),
                Align2::CENTER_TOP,
                label,
                FontId::proportional(9.0),
                text_col,
            );
        }
    }
    for i in 0..=4 {
        let t = i as f32 / 4.0;
        let v = y_min + t * (y_max - y_min);
        let y = y_of(v);
        p.line_segment(
            [Pos2::new(inner.left(), y), Pos2::new(inner.right(), y)],
            Stroke::new(1.0_f32, grid_col),
        );
        let decimals = if (y_max - y_min).abs() <= 2.0 { 2 } else { 0 };
        p.text(
            Pos2::new(inner.left() - 4.0, y),
            Align2::RIGHT_CENTER,
            format!("{v:.decimals$}"),
            FontId::proportional(9.0),
            text_col,
        );
    }
    p.text(
        Pos2::new(inner.left() - 38.0, rect.top() + 2.0),
        Align2::LEFT_TOP,
        y_suffix,
        FontId::proportional(9.0),
        text_col,
    );
    p.text(
        Pos2::new(inner.right(), inner.bottom() + 2.0),
        Align2::RIGHT_TOP,
        x_suffix,
        FontId::proportional(9.0),
        text_col,
    );

    for s in series {
        let mut points: Vec<Pos2> = Vec::with_capacity(s.points.len());
        for &(x, v) in &s.points {
            let y = y_of(v);
            if y.is_finite() && y >= inner.top() - 1.0 && y <= inner.bottom() + 1.0 {
                points.push(Pos2::new(x_of(x), y));
            }
        }
        if points.len() < 2 {
            continue;
        }
        if s.fill {
            let mut poly = points.clone();
            poly.push(Pos2::new(points[points.len() - 1].x, inner.bottom()));
            poly.push(Pos2::new(points[0].x, inner.bottom()));
            p.add(Shape::Path(egui::epaint::PathShape {
                points: poly,
                closed: true,
                fill: s.color.gamma_multiply(0.10),
                stroke: Stroke::NONE.into(),
            }));
        }
        p.add(Shape::line(points, Stroke::new(1.6_f32, s.color)));
    }

    ui.horizontal_wrapped(|ui| {
        for s in series {
            ui.colored_label(s.color, "●");
            ui.small(s.label);
        }
    });
}

/// A log-frequency response plot (20 Hz – 20 kHz) with a dB y-axis.
///
/// Styled like the headphone EQ curve and the soundfield radar: same panel
/// colour, same muted grid, same 9 pt axis labels. Every plugin graph in the app
/// reads the same way on purpose — a second visual language would make two
/// curves that mean the same thing look different.
pub fn log_frequency_plot(
    ui: &mut Ui,
    y_min: f32,
    y_max: f32,
    y_suffix: &str,
    series: &[PlotSeries<'_>],
    height: f32,
) {
    curve_plot(
        ui, 20.0, 20_000.0, true, y_min, y_max, "Hz", y_suffix, series, height,
    );
}

/// A linear x/y plot for transfer curves (device in/out, limiter I/O).
#[allow(clippy::too_many_arguments)]
pub fn linear_plot(
    ui: &mut Ui,
    x_min: f32,
    x_max: f32,
    x_suffix: &str,
    y_min: f32,
    y_max: f32,
    y_suffix: &str,
    series: &[PlotSeries<'_>],
    height: f32,
) {
    curve_plot(
        ui, x_min, x_max, false, y_min, y_max, x_suffix, y_suffix, series, height,
    );
}

// ── Limiter rack ─────────────────────────────────────────────────────────────

/// The rack's shared level scale, dBTP. It runs past 0 so inter-sample overs
/// are visible before the limiter catches them, and down to -36 so a quiet
/// master's peaks still move.
pub const RACK_MIN_DB: f32 = -36.0;
pub const RACK_MAX_DB: f32 = 6.0;

/// The tick marks the rails carry: dense where the ceiling decision lives,
/// sparse toward the floor.
const RACK_TICKS: [f32; 11] = [
    6.0, 3.0, 0.0, -3.0, -6.0, -9.0, -12.0, -15.0, -18.0, -27.0, -36.0,
];

/// LED pitch on the level banks: 1.5 dB per segment, so the 42 dB span is
/// exactly 28 segments.
const RACK_LED_DB: f32 = 1.5;
/// Reduction bank: 1 dB per LED, kindled from the top down.
const GR_LED_DB: f32 = 1.0;
/// How deep the reduction bank goes, dB of attenuation.
const GR_BOTTOM_DB: f32 = 12.0;
/// Dark gap between LED segments.
const LED_GAP: f32 = 1.0;

/// What the rack's own controls asked for this frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct RackReply {
    /// The ceiling a triangle drag landed on, dBTP. The caller clamps it into
    /// its own setting range; the rack's scale is wider than the setting's.
    pub ceiling_db: Option<f32>,
    /// A click anywhere on the rack: clear the hold ticks and the max-GR
    /// latch, the same reset a click on a level card performs.
    pub reset: bool,
}

/// Where the three banks and two rails sit inside the rack's allocation.
///
/// The input and output banks carry one lane per render channel; the reduction
/// bank is a single lane showing the worst reduction across all channels, which
/// is the one number a gain-reduction meter is read for.
#[derive(Clone, Debug)]
struct RackGeometry {
    top: f32,
    bottom: f32,
    scale_left: Rect,
    scale_right: Rect,
    input: Vec<Rect>,
    reduction: Rect,
    output: Vec<Rect>,
}

impl RackGeometry {
    /// Lanes are per bank: a bed render has one input lane per slot while the
    /// master bank keeps the limiter's own channel count. `top_pad` is the
    /// header height; the captions and labels are drawn against [`Self::top`].
    fn layout_banks(rect: Rect, in_lanes: usize, out_lanes: usize, top_pad: f32) -> Self {
        let ni = in_lanes.max(1);
        let no = out_lanes.max(1);
        // Fixed chrome: two 30 px scale rails, two 4 px rail gaps, two 20 px
        // inter-bank gaps. Inside a bank, lanes are separated by 4 px.
        let fixed = 30.0 * 2.0 + 4.0 * 2.0 + 20.0 * 2.0;
        let gaps = 4.0 * ((ni as f32 - 1.0) + (no as f32 - 1.0));
        let lanes = (ni + 1 + no) as f32; // input ni + reduction 1 + output no
        let lane_w = ((rect.width() - fixed - gaps) / lanes).clamp(2.0, 18.0);
        let bank_w = |lanes: usize| {
            let k = lanes as f32;
            lane_w * k + 4.0 * (k - 1.0).max(0.0)
        };
        let cluster = fixed + bank_w(ni) + bank_w(no) + bank_w(1);
        // Two header rows: the bank captions on the first, one channel label
        // per lane on the second. A single row overlapped them as soon as a
        // bank carried more than two lanes.
        let top = rect.top() + top_pad;
        // 30 px at the bottom carries the numeric strip: the latched pre/post
        // peaks on one row and the max-GR readout on the next. A very short
        // rack keeps a drawable bar rather than collapsing to zero height.
        let bottom = (rect.bottom() - 30.0).max(top + 30.0);
        let mut x = rect.center().x - cluster * 0.5;
        let bank = |x: &mut f32, lanes: usize| {
            let mut rects = Vec::with_capacity(lanes);
            for i in 0..lanes {
                let left = *x + i as f32 * (lane_w + 4.0);
                rects.push(Rect::from_min_max(
                    Pos2::new(left, top),
                    Pos2::new(left + lane_w, bottom),
                ));
            }
            *x += bank_w(lanes);
            rects
        };
        let scale_left = Rect::from_min_max(Pos2::new(x, top), Pos2::new(x + 30.0, bottom));
        x += 30.0 + 4.0;
        let input = bank(&mut x, ni);
        x += 20.0;
        let reduction = bank(&mut x, 1).remove(0);
        x += 20.0;
        let output = bank(&mut x, no);
        x += 4.0;
        let scale_right = Rect::from_min_max(Pos2::new(x, top), Pos2::new(x + 30.0, bottom));
        Self {
            top,
            bottom,
            scale_left,
            scale_right,
            input,
            reduction,
            output,
        }
    }

    /// The shared dBTP scale for the input and output banks: +6 at the top.
    fn y_of(&self, db: f32) -> f32 {
        self.bottom - level_fraction(db) * (self.bottom - self.top)
    }

    /// Inverse of [`Self::y_of`], for dragging the ceiling handle.
    fn db_at(&self, y: f32) -> f32 {
        let t = ((y - self.top) / (self.bottom - self.top)).clamp(0.0, 1.0);
        RACK_MAX_DB - t * (RACK_MAX_DB - RACK_MIN_DB)
    }

    /// The reduction scale is inverted: 0 dB of attenuation sits at the top and
    /// the bank kindles downward, so a lit column reads as "this much taken off".
    fn gr_y_of(&self, magnitude_db: f32) -> f32 {
        let t = (magnitude_db / GR_BOTTOM_DB).clamp(0.0, 1.0);
        self.top + t * (self.bottom - self.top)
    }
}

/// Where a level sits in the rack's colour convention: green to -18 dBTP,
/// amber from there up to the ceiling, red at and above it. Red is the
/// ceiling's warning rather than a fixed 0 dBFS mark, because the ceiling is
/// what the operator set — so +3 dBTP with a -1 dBTP ceiling is red, and the
/// +0..+6 overs above full scale are visible on the same scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LedZone {
    Green,
    Amber,
    Red,
}

fn rack_led_zone(db: f32, ceiling_db: f32) -> LedZone {
    if db >= ceiling_db {
        LedZone::Red
    } else if db >= -18.0 {
        LedZone::Amber
    } else {
        LedZone::Green
    }
}

fn rack_led_color(ui: &Ui, db: f32, ceiling_db: f32) -> Color32 {
    match rack_led_zone(db, ceiling_db) {
        LedZone::Red => tone(
            ui,
            Color32::from_rgb(222, 84, 66),
            Color32::from_rgb(188, 42, 28),
        ),
        LedZone::Amber => tone(
            ui,
            Color32::from_rgb(216, 178, 58),
            Color32::from_rgb(168, 128, 14),
        ),
        LedZone::Green => tone(
            ui,
            Color32::from_rgb(96, 176, 92),
            Color32::from_rgb(30, 122, 60),
        ),
    }
}

/// Short channel names in the engine's render order, for the rack's lane
/// labels. The count comes from the telemetry; the table comes from
/// `abras_core::mask` rather than from hand-written strings, so a layout change
/// in the engine moves the labels with it. Counts the engine has no named
/// order for fall back to channel numbers: a wrong speaker name is worse than
/// no name.
///
/// A count of 16 is the WFX 9.1.6 set here. The other 16-channel bed — the
/// exact BS.2051 set with `FWL/FWR/TSL/TSR` — is named from its resolved slot
/// list by [`limiter_bed_rack`], which is where a 16-lane bed is drawn; this
/// count-only fallback cannot tell the two apart and does not guess.
fn rack_channel_labels(channels: usize) -> Vec<String> {
    use abras_core::dsp::{
        MASK_5_1, MASK_7_1, MASK_7_1_4, MASK_9_1_6, MASK_ALL_SLOTS, MASK_STEREO,
    };
    let mask = match channels {
        2 => Some(MASK_STEREO),
        6 => Some(MASK_5_1),
        8 => Some(MASK_7_1),
        12 => Some(MASK_7_1_4),
        16 => Some(MASK_9_1_6),
        22 => Some(MASK_ALL_SLOTS),
        _ => None,
    };
    let names: Vec<&'static str> = mask.map_or_else(Vec::new, |m| {
        abras_core::mask::Slot::ALL_22
            .iter()
            .filter(|s| m & s.bit() != 0)
            .map(|s| s.name())
            .collect()
    });
    (0..channels)
        .map(|c| {
            names
                .get(c)
                .map_or_else(|| (c + 1).to_string(), |s| (*s).to_string())
        })
        .collect()
}

/// Fraction of a level bar filled by `db` on the shared -36..+6 dBTP scale:
/// 1.0 at +6, 0.0 at -36. The level cards and the limiter rack share it, so
/// the two meters cannot disagree about where a level sits.
fn level_fraction(db: f32) -> f32 {
    // Test-only: pretend the scale ends at 0 dBFS, the last-frame/old-rack
    // behaviour R5 reported. `ABRAS_SABOTAGE_RACK_ZERO_TOP=1`.
    fn zero_top_sabotage() -> bool {
        #[cfg(test)]
        {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                matches!(
                    std::env::var("ABRAS_SABOTAGE_RACK_ZERO_TOP")
                        .ok()
                        .as_deref(),
                    Some("1") | Some("true")
                )
            })
        }
        #[cfg(not(test))]
        {
            false
        }
    }
    let top = if zero_top_sabotage() {
        0.0
    } else {
        RACK_MAX_DB
    };
    ((db - RACK_MIN_DB) / (top - RACK_MIN_DB)).clamp(0.0, 1.0)
}

/// Which colour law a bar's lit segments follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LedPalette {
    /// The level ramp: green, amber, and red at the ceiling. Post-limiter
    /// output and every level card use this.
    Level,
    /// One dark red for the whole bar: the source signal *before* the limiter,
    /// which is expected to exceed the ceiling and so must not read as a level
    /// zone or as a failure. It stays visually distinct from the output bank
    /// painted beside it.
    PreLimit,
}

/// The pre-limiter signal's colour, in both themes: a dark red deliberately
/// outside the green/amber/red level ramp (and darker than the ramp's own red,
/// which means "the limiter failed").
fn pre_limit_led_color(dark_mode: bool) -> Color32 {
    /// `ABRAS_SABOTAGE_RACK_PRE_LIMIT_COLOR=1`: paint the pre-limiter bank in
    /// the ramp's amber instead, so the palette test reds.
    fn color_sabotage() -> bool {
        #[cfg(test)]
        {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                matches!(
                    std::env::var("ABRAS_SABOTAGE_RACK_PRE_LIMIT_COLOR")
                        .ok()
                        .as_deref(),
                    Some("1") | Some("true")
                )
            })
        }
        #[cfg(not(test))]
        {
            false
        }
    }
    if color_sabotage() {
        return if dark_mode {
            Color32::from_rgb(216, 178, 58)
        } else {
            Color32::from_rgb(168, 128, 14)
        };
    }
    if dark_mode {
        Color32::from_rgb(150, 34, 40)
    } else {
        Color32::from_rgb(120, 20, 28)
    }
}

/// One segmented LED bar with an unlit backdrop and a floating hold tick, on
/// the shared dBTP scale. `ceiling_db` is where the red zone starts: the
/// limiter's ceiling on the rack, and 0 dBFS on a level card, where red means
/// an inter-sample over. `palette` is the colour law for the lit segments.
fn led_bar(
    ui: &Ui,
    p: &egui::Painter,
    bar: Rect,
    level_db: f32,
    hold_db: f32,
    ceiling_db: f32,
    palette: LedPalette,
) {
    let unlit = tone(ui, Color32::from_gray(38), Color32::from_gray(202));
    let h = bar.height();
    let mut db = RACK_MIN_DB;
    while db < RACK_MAX_DB - 1e-3 {
        let hi = db + RACK_LED_DB;
        let y_hi = bar.bottom() - level_fraction(hi) * h;
        let y_lo = bar.bottom() - level_fraction(db) * h;
        let r = Rect::from_min_max(
            Pos2::new(bar.left(), y_hi + LED_GAP * 0.5),
            Pos2::new(bar.right(), y_lo - LED_GAP * 0.5),
        );
        // A segment lights once the bar covers half of it; lighting on the
        // bottom edge would make the bar read one LED high at every step.
        let lit = level_db >= db + RACK_LED_DB * 0.5;
        let color = if lit {
            match palette {
                LedPalette::Level => rack_led_color(ui, db + RACK_LED_DB * 0.5, ceiling_db),
                LedPalette::PreLimit => pre_limit_led_color(ui.visuals().dark_mode),
            }
        } else {
            unlit
        };
        p.rect_filled(r, 1.0, color);
        db = hi;
    }
    if hold_db.is_finite() && hold_db > RACK_MIN_DB {
        let y = bar.bottom() - level_fraction(hold_db) * h;
        p.rect_filled(
            Rect::from_min_max(
                Pos2::new(bar.left() - 2.0, y - 1.0),
                Pos2::new(bar.right() + 2.0, y + 1.0),
            ),
            1.0,
            tone(ui, Color32::from_gray(235), Color32::from_gray(20)),
        );
    }
}

/// One segmented level bank: 28 LEDs on the shared scale plus an independent
/// floating hold mark.
fn level_bank(
    ui: &Ui,
    p: &egui::Painter,
    lane: Rect,
    follower: &abras_core::meter::PpmFollower,
    ceiling_db: f32,
) {
    led_bar(
        ui,
        p,
        lane,
        follower.db() as f32,
        follower.hold_db() as f32,
        ceiling_db,
        LedPalette::Level,
    );
}

/// The calibration's derived units, as the widget's readout line.
fn calibration_summary(cal: &abras_core::transducer::TransducerCalibration) -> String {
    if !cal.enabled {
        return "off — the selected profile's own drive parameters".to_string();
    }
    format!(
        "= {:.1} dB SPL/V · {:.3} V peak at 0 dBFS",
        cal.sensitivity_db_v(),
        cal.drive_peak_v()
    )
}

/// Editable calibration for the excursion monitor: the driver's voice-coil
/// resistance, its sensitivity in **dB SPL per mW**, and the listening level a
/// full-scale sine is taken to produce. Returns true when a value changed.
///
/// Self-contained: the caller only owns a
/// [`abras_core::transducer::TransducerCalibration`] and persists it. The
/// conversion to dB SPL per V rms and to the peak drive voltage is shown live,
/// because that is the unit the electro-mechanical model consumes:
/// `dB/V = dB/mW + 10·log10(1000 / R)`, `V_peak = √2 · 10^((SPL − dB/V)/20)`.
/// The checkbox is the opt-in: while it is off the selected profile's own
/// electrical parameters drive the model, and the built-in assessment is
/// bit-identical to the legacy monitor.
/// Called from the TruePeak tab (`App::tab_true_peak`).
pub fn transducer_calibration(
    ui: &mut Ui,
    calibration: &mut abras_core::transducer::TransducerCalibration,
) -> bool {
    let mut changed = false;
    changed |= ui
        .checkbox(&mut calibration.enabled, "calibrate driver")
        .on_hover_text(
            "Apply the values below to the selected profile. Off keeps the profile's own \
             electrical parameters, so the assessment stays bit-identical to the built-in scale.",
        )
        .changed();
    ui.add_enabled_ui(calibration.enabled, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.label("driver R");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut calibration.re0_ohm)
                        .range(1.0..=2000.0)
                        .speed(1.0)
                        .suffix(" Ω"),
                )
                .on_hover_text(
                    "Voice-coil DC resistance. Replaces the profile's Re0 in the electrical ODE \
                     and in the i²R voice-coil heating.",
                )
                .changed();
            ui.label("sensitivity");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut calibration.sensitivity_db_mw)
                        .range(60.0..=140.0)
                        .speed(0.1)
                        .suffix(" dB SPL/mW"),
                )
                .on_hover_text(
                    "Manufacturer sensitivity, dB SPL per mW into the resistance above. \
                     The readout converts it to dB SPL per V.",
                )
                .changed();
            ui.label("0 dBFS =");
            changed |= ui
                .add(
                    egui::DragValue::new(&mut calibration.drive_spl_db)
                        .range(40.0..=130.0)
                        .speed(0.5)
                        .suffix(" dB SPL"),
                )
                .on_hover_text(
                    "Listening level the assessment is scaled to: the SPL a full-scale sine \
                     is taken to produce.",
                )
                .changed();
        });
    });
    ui.weak(calibration_summary(calibration));
    changed
}

/// Which channel set the rack's input bank carries.
#[derive(Clone, Copy)]
enum RackLanes<'a> {
    /// The limiter's own telemetry channels: the stereo rack's historical face.
    Limiter,
    /// The renderer's bed slots, fed from the card's per-slot ballistic levels.
    /// Constructed by [`limiter_bed_rack`] from the TruePeak tab.
    Bed {
        levels: &'a [abras_core::meter::PpmFollower],
        slots: &'a [abras_core::mask::Slot],
    },
}

/// Test-only: paint every bed lane at one fixed value instead of its slot's
/// own level, so the lane-tracking test reds.
/// `ABRAS_SABOTAGE_RACK_BED_FABRICATE=1`.
fn rack_bed_fabricate_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_RACK_BED_FABRICATE")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The level the fabricated lanes sit at, dB: above the floor and below the
/// ceiling, so a lane painted with it is visibly lying rather than resting.
const RACK_FABRICATED_DB: f32 = -6.0;

/// The two numbers a lane paints: the bar and its floating hold tick, dB.
type LaneLevel = (f32, f32);

/// The bed bank's labels: one engine slot name per lane, in render order.
fn bed_lane_labels(slots: &[abras_core::mask::Slot]) -> Vec<String> {
    slots.iter().map(|s| s.name().to_string()).collect()
}

/// The bed bank's levels: one entry per layout slot, read from the card's own
/// per-slot ballistic followers. A slot the display does not carry rests at the
/// PPM floor — silence is a real level, not an invented one. The sabotage flag
/// replaces every lane with the same fixed value, so a test that checks each
/// lane tracks its own slot goes red.
fn bed_lane_levels(
    levels: &[abras_core::meter::PpmFollower],
    slots: &[abras_core::mask::Slot],
) -> Vec<LaneLevel> {
    let fabricate = rack_bed_fabricate_sabotage();
    slots
        .iter()
        .map(|slot| {
            if fabricate {
                return (RACK_FABRICATED_DB, RACK_FABRICATED_DB);
            }
            levels.get(slot.index()).map_or(
                (
                    abras_core::meter::PPM_FLOOR_DB as f32,
                    abras_core::meter::PPM_FLOOR_DB as f32,
                ),
                |f| (f.db() as f32, f.hold_db() as f32),
            )
        })
        .collect()
}

/// The input-bank caption for a bed of `slots` lanes.
fn bed_caption(slots: usize) -> &'static str {
    match slots {
        6 => "BED 5.1",
        8 => "BED 7.1",
        12 => "BED 7.1.4",
        16 => "BED 9.1.6",
        _ => "BED SLOTS",
    }
}

/// `ABRAS_SABOTAGE_RACK_READOUT_ZERO=1`: render an unmeasured latch as
/// `+0.0 dBTP` / `0.0 dB` instead of the unavailable marker, the invented-zero
/// reading the strip must never show. The readout tests go red.
fn rack_readout_zero_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FLAG.get_or_init(|| {
            matches!(
                std::env::var("ABRAS_SABOTAGE_RACK_READOUT_ZERO")
                    .ok()
                    .as_deref(),
                Some("1") | Some("true")
            )
        })
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// One latched peak as the rack's strip prints it. A latch still at −∞ has not
/// been given a reading — that is not the same as 0 dBTP — so it renders as an
/// em dash.
fn rack_peak_text(label: &str, db: f64) -> String {
    if db.is_finite() {
        format!("{label} {db:+.1} dBTP")
    } else if rack_readout_zero_sabotage() {
        format!("{label} {:+.1} dBTP", 0.0)
    } else {
        format!("{label} —")
    }
}

/// The loudest channel's latched peak, pre- or post-limiter.
fn rack_peak_db(display: &abras_core::meter::LimiterDisplay, pre: bool) -> f64 {
    (0..display.channel_count())
        .map(|c| {
            if pre {
                display.peak_input_db(c)
            } else {
                display.peak_output_db(c)
            }
        })
        .fold(f64::NEG_INFINITY, f64::max)
}

fn rack_pre_text(display: &abras_core::meter::LimiterDisplay) -> String {
    rack_peak_text("PRE", rack_peak_db(display, true))
}

fn rack_post_text(display: &abras_core::meter::LimiterDisplay) -> String {
    rack_peak_text("POST", rack_peak_db(display, false))
}

/// Has the display consumed a reading whose peak was measurable? The maximum
/// reduction is a latch initialized to 0.0, so "no reading yet" and "read, and
/// nothing was reduced" both read 0.0; only the peak latches can tell them
/// apart.
fn rack_has_reading(display: &abras_core::meter::LimiterDisplay) -> bool {
    rack_peak_db(display, true).is_finite() || rack_peak_db(display, false).is_finite()
}

fn rack_gr_text(display: &abras_core::meter::LimiterDisplay) -> String {
    if rack_has_reading(display) {
        format!("MAX GR {:.1} dB", display.max_reduction_db())
    } else if rack_readout_zero_sabotage() {
        format!("MAX GR {:.1} dB", 0.0)
    } else {
        "MAX GR —".to_string()
    }
}

/// Live limiter rack: input level, gain reduction (inverted), and output level
/// as segmented LED banks on one dBTP scale, with independent floating
/// peak-hold marks and a draggable true-peak ceiling on either rail.
///
/// The caller owns the ceiling: a drag is returned as [`RackReply::ceiling_db`]
/// and the tab writes it into settings, so the rack never edits state it does
/// not own.
///
/// The input bank — the source, before the limiter — is painted in one dark red
/// at every level, visually distinct from the post-limiter output's
/// green/amber/red ramp. The strip under the banks prints the latched pre/post
/// true peaks and the held maximum reduction; a latch with no reading prints as
/// `—`, never as 0.
pub fn limiter_rack(
    ui: &mut Ui,
    display: &abras_core::meter::LimiterDisplay,
    ceiling_db: f64,
    guard_db: f64,
    height: f32,
) -> RackReply {
    rack_body(
        ui,
        display,
        RackLanes::Limiter,
        ceiling_db,
        guard_db,
        height,
    )
}

/// The rack over a multichannel render: the input bank is the render layout's
/// bed, one lane per slot, fed from the card's real per-slot levels; the
/// reduction and output banks stay the stereo master limiter, which is where
/// the float-to-int conversion happens. `levels` is the card's ballistic
/// follower slice (`SLOTS + OUT_CHANNELS` long), `slots` the order the render
/// actually resolved.
///
/// No lane is decorative: a bed lane reads its slot's follower, a master lane
/// reads the limiter's own output telemetry, and a slot the card does not carry
/// rests at the floor rather than showing an invented level.
/// Called from the TruePeak tab (`App::tab_true_peak`).
pub fn limiter_bed_rack(
    ui: &mut Ui,
    display: &abras_core::meter::LimiterDisplay,
    levels: &[abras_core::meter::PpmFollower],
    slots: &[abras_core::mask::Slot],
    ceiling_db: f64,
    guard_db: f64,
    height: f32,
) -> RackReply {
    rack_body(
        ui,
        display,
        RackLanes::Bed { levels, slots },
        ceiling_db,
        guard_db,
        height,
    )
}

/// Force the rack back to its historical two-lane face, so the N-lane rack
/// tests red. The production stub is `false`.
///
/// This leg lives in the GUI crate on purpose: the core sabotage legs are
/// `#[cfg(test)]` inside `abras-core`, and the GUI test target links
/// `abras-core` as an ordinary dependency, so those legs are dead here.
#[cfg(test)]
fn rack_stereo_only_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        matches!(
            std::env::var("ABRAS_SABOTAGE_RACK_STEREO_ONLY")
                .ok()
                .as_deref(),
            Some("1") | Some("true")
        )
    })
}

#[cfg(not(test))]
fn rack_stereo_only_sabotage() -> bool {
    false
}

/// Lanes the rack paints: one per telemetry channel the display carries.
/// A stereo render gives two, a 7.1.4 render twelve.
fn rack_limiter_lanes(display: &abras_core::meter::LimiterDisplay) -> usize {
    let n = display.channel_count().max(1);
    if rack_stereo_only_sabotage() {
        n.min(2)
    } else {
        n
    }
}

fn rack_body(
    ui: &mut Ui,
    display: &abras_core::meter::LimiterDisplay,
    lanes: RackLanes<'_>,
    ceiling_db: f64,
    guard_db: f64,
    height: f32,
) -> RackReply {
    // The settings are f64; the face is painted in f32 like every other widget.
    let ceiling_db = ceiling_db as f32;
    let guard_db = guard_db as f32;
    let v = ui.visuals().clone();
    let want = Vec2::new(ui.available_width(), height.max(60.0));
    let (resp, p) = ui.allocate_painter(want, Sense::click());
    let out_channels = rack_limiter_lanes(display);
    let (in_labels, in_levels) = match lanes {
        RackLanes::Limiter => {
            let labels = rack_channel_labels(out_channels);
            let levels = (0..out_channels)
                .map(|c| {
                    display.input.get(c).map_or(
                        (
                            abras_core::meter::PPM_FLOOR_DB as f32,
                            abras_core::meter::PPM_FLOOR_DB as f32,
                        ),
                        |f| (f.db() as f32, f.hold_db() as f32),
                    )
                })
                .collect();
            (labels, levels)
        }
        RackLanes::Bed { levels, slots } => {
            (bed_lane_labels(slots), bed_lane_levels(levels, slots))
        }
    };
    let in_channels = in_levels.len().max(1);
    // The bed rack spends one extra header row on the sentence that says what
    // its lanes are versus what the reduction and ceiling do; a rack too short
    // to carry that row keeps the compact header instead of overlapping it.
    let bed_note = matches!(lanes, RackLanes::Bed { .. }) && height >= 120.0;
    let top_pad = if bed_note { 38.0 } else { 26.0 };
    let g = RackGeometry::layout_banks(resp.rect, in_channels, out_channels, top_pad);
    let mut reply = RackReply::default();

    let unlit = tone(ui, Color32::from_gray(38), Color32::from_gray(202));
    let grid = v.widgets.noninteractive.bg_stroke.color;

    // Rail ticks, the same on both sides so a bar can be read against the
    // nearest rail whichever bank it is in.
    for db in RACK_TICKS {
        let y = g.y_of(db);
        let label = if db > 0.0 {
            format!("{db:+.0}")
        } else {
            format!("{db:.0}")
        };
        p.text(
            Pos2::new(g.scale_left.right() - 4.0, y),
            Align2::RIGHT_CENTER,
            &label,
            FontId::monospace(9.0),
            v.weak_text_color(),
        );
        p.text(
            Pos2::new(g.scale_right.left() + 4.0, y),
            Align2::LEFT_CENTER,
            &label,
            FontId::monospace(9.0),
            v.weak_text_color(),
        );
        p.line_segment(
            [
                Pos2::new(g.scale_left.right() - 2.0, y),
                Pos2::new(g.scale_left.right(), y),
            ],
            Stroke::new(1.0_f32, grid),
        );
        p.line_segment(
            [
                Pos2::new(g.scale_right.left(), y),
                Pos2::new(g.scale_right.left() + 2.0, y),
            ],
            Stroke::new(1.0_f32, grid),
        );
    }

    // Bank captions across the top, with the channel letters above their lanes.
    // The rows sit against `g.top`, so the bed rack's extra explanatory row
    // shifts both of them down without a second set of constants.
    let caption = |x: f32, text: &str| {
        p.text(
            Pos2::new(x, g.top - 25.0),
            Align2::CENTER_TOP,
            text,
            FontId::proportional(9.0),
            v.weak_text_color(),
        );
    };
    let bank_center = |lanes: &[Rect]| {
        let first = lanes.first().map_or(0.0, Rect::left);
        let last = lanes.last().map_or(first, Rect::right);
        (first + last) * 0.5
    };
    match lanes {
        RackLanes::Limiter => {
            caption(bank_center(&g.input), "INPUT");
            caption(g.reduction.center().x, "REDUCTION");
            caption(bank_center(&g.output), "OUTPUT");
        }
        RackLanes::Bed { slots, .. } => {
            caption(bank_center(&g.input), bed_caption(slots.len()));
            caption(g.reduction.center().x, "MASTER GR");
            caption(bank_center(&g.output), "MASTER L R");
            if bed_note {
                p.text(
                    Pos2::new(resp.rect.center().x, resp.rect.top() + 1.0),
                    Align2::CENTER_TOP,
                    "lanes = bed slot levels · GR/ceiling = stereo master at float-to-int \
                     (f64 cannot clip)",
                    FontId::proportional(8.0),
                    v.weak_text_color(),
                );
            }
        }
    }
    let out_labels = match lanes {
        RackLanes::Limiter => rack_channel_labels(out_channels),
        RackLanes::Bed { .. } if out_channels == 2 => {
            vec!["L".to_string(), "R".to_string()]
        }
        RackLanes::Bed { .. } => rack_channel_labels(out_channels),
    };
    for (banks, labels) in [(&g.input, &in_labels), (&g.output, &out_labels)] {
        for (c, lane) in banks.iter().enumerate() {
            if let Some(label) = labels.get(c) {
                p.text(
                    Pos2::new(lane.center().x, g.top - 13.0),
                    Align2::CENTER_TOP,
                    label,
                    FontId::monospace(8.0),
                    v.weak_text_color(),
                );
            }
        }
    }

    // Input bank: one lane per slot (or per limiter channel on the stereo
    // rack), each reading its own real level. Output bank: the limiter's own
    // post-limiter channels — the master L/R at the float-to-int conversion.
    // Only the stereo rack's input bank *is* the limiter's pre-limiter signal;
    // a bed lane is a slot level, so it keeps the level ramp rather than
    // claiming to be limiter input.
    let in_palette = if matches!(lanes, RackLanes::Limiter) {
        LedPalette::PreLimit
    } else {
        LedPalette::Level
    };
    for (lane, (db, hold)) in g.input.iter().zip(in_levels.iter()) {
        led_bar(ui, &p, *lane, *db, *hold, ceiling_db, in_palette);
    }
    for c in 0..out_channels {
        if let (Some(lane), Some(f)) = (g.output.get(c), display.output.get(c)) {
            level_bank(ui, &p, *lane, f, ceiling_db);
        }
    }

    // Latched peaks: the maximum of every block since reset, drawn as a thin
    // line so a loud frame stays visible after the ballistic bar and its
    // 1.5 s hold tick have fallen. On the output bank red means the post-limiter
    // true peak went over the ceiling — the limiter failed, not merely passed
    // level. That is the "failing peak" record, and it is a peak, never the last
    // block.
    let latch_gray = tone(ui, Color32::from_gray(210), Color32::from_gray(60));
    let latch_red = tone(
        ui,
        Color32::from_rgb(222, 84, 66),
        Color32::from_rgb(188, 42, 28),
    );
    for c in 0..out_channels {
        // The stereo rack's thin block-latch line sits above the ballistic bar;
        // a bed lane already carries its slot's own hold tick from `led_bar`.
        if matches!(lanes, RackLanes::Limiter) {
            let in_db = display.peak_input_db(c) as f32;
            if in_db.is_finite()
                && in_db > RACK_MIN_DB
                && let Some(lane) = g.input.get(c)
            {
                let y = g.y_of(in_db);
                p.line_segment(
                    [
                        Pos2::new(lane.left() - 1.0, y),
                        Pos2::new(lane.right() + 1.0, y),
                    ],
                    Stroke::new(1.5_f32, latch_gray),
                );
            }
        }
        let out_db = display.peak_output_db(c) as f32;
        if out_db.is_finite()
            && out_db > RACK_MIN_DB
            && let Some(lane) = g.output.get(c)
        {
            let y = g.y_of(out_db);
            let over = out_db > ceiling_db;
            p.line_segment(
                [
                    Pos2::new(lane.left() - 1.0, y),
                    Pos2::new(lane.right() + 1.0, y),
                ],
                Stroke::new(
                    if over { 2.0_f32 } else { 1.5_f32 },
                    if over { latch_red } else { latch_gray },
                ),
            );
        }
    }
    // A red cap on the output bank while any channel's peak is over the
    // ceiling, even if that peak has scrolled above the +6 dBTP top of the scale.
    let failed =
        (0..out_channels).any(|c| display.peak_output_db(c) > f64::from(ceiling_db) + 0.05);
    if failed && let (Some(first), Some(last)) = (g.output.first(), g.output.last()) {
        p.rect_filled(
            Rect::from_min_max(
                Pos2::new(first.left(), g.top),
                Pos2::new(last.right(), g.top + 3.0),
            ),
            1.0,
            latch_red,
        );
    }

    // Reduction bank: 12 one-dB LEDs kindling downward, then the held tick.
    // One lane shows the worst reduction across every channel.
    let gr_color = tone(
        ui,
        Color32::from_rgb(226, 92, 74),
        Color32::from_rgb(178, 30, 18),
    );
    let lane = g.reduction;
    let gr_db = display
        .reduction
        .iter()
        .map(|f| f.db())
        .fold(0.0_f64, f64::max) as f32;
    let gr_hold = display
        .reduction
        .iter()
        .map(|f| f.hold_db())
        .fold(0.0_f64, f64::max) as f32;
    let mut db = 0.0f32;
    while db < GR_BOTTOM_DB - 1e-3 {
        let next = db + GR_LED_DB;
        let r = Rect::from_min_max(
            Pos2::new(lane.left(), g.gr_y_of(db) + LED_GAP * 0.5),
            Pos2::new(lane.right(), g.gr_y_of(next) - LED_GAP * 0.5),
        );
        let lit = gr_db >= db + GR_LED_DB * 0.5;
        p.rect_filled(r, 1.0, if lit { gr_color } else { unlit });
        db = next;
    }
    if gr_hold > 0.0 {
        let y = g.gr_y_of(gr_hold);
        p.rect_filled(
            Rect::from_min_max(
                Pos2::new(lane.left() - 2.0, y - 1.0),
                Pos2::new(lane.right() + 2.0, y + 1.0),
            ),
            1.0,
            tone(ui, Color32::from_gray(235), Color32::from_gray(20)),
        );
    }
    // The GR scale labels live in the gap left of the bank, small enough to
    // clear the input lane they sit beside.
    for mark in [0.0, -3.0, -6.0, -9.0, -12.0f32] {
        p.text(
            Pos2::new(lane.left() - 2.0, g.gr_y_of(-mark)),
            Align2::RIGHT_CENTER,
            format!("{mark:.0}"),
            FontId::monospace(8.0),
            v.weak_text_color(),
        );
    }

    // Numeric strip. Peaks and the max-GR latch are numbers the display already
    // carries; the rest of the limiter report (attack/release, lookahead,
    // latency, style, drive) is file data in `limiter::Report`, which this rack
    // is not given — the HUD renders it. The pre peak is printed only where the
    // input bank really is the limiter's input; on a bed rack the lanes are
    // slot levels and a "PRE" number under them would be misattributed.
    let max_gr = display.max_reduction_db();
    let gr_text_col = if max_gr > 0.05 {
        gr_color
    } else {
        v.weak_text_color()
    };
    let strip_y = g.bottom + 8.0;
    if matches!(lanes, RackLanes::Limiter) {
        p.text(
            Pos2::new(resp.rect.left() + 1.0, strip_y),
            Align2::LEFT_CENTER,
            rack_pre_text(display),
            FontId::monospace(9.0),
            pre_limit_led_color(v.dark_mode),
        );
    }
    p.text(
        Pos2::new(resp.rect.right() - 1.0, strip_y),
        Align2::RIGHT_CENTER,
        rack_post_text(display),
        FontId::monospace(9.0),
        v.weak_text_color(),
    );
    p.text(
        Pos2::new(g.reduction.center().x, strip_y + 12.0),
        Align2::CENTER_CENTER,
        rack_gr_text(display),
        FontId::monospace(9.0),
        gr_text_col,
    );

    // Ceiling and guard lines run rail to rail so the two banks cannot disagree
    // about where the ceiling is. The guard is dashed: it is an aim, not a law.
    let ceil_y = g.y_of(ceiling_db);
    let x0 = g.input[0].left() - 2.0;
    let x1 = g.output.last().map_or(lane.right(), |r| r.right()) + 2.0;
    let ceil_stroke = Stroke::new(
        1.0_f32,
        tone(ui, Color32::from_gray(235), Color32::from_gray(25)),
    );
    p.line_segment([Pos2::new(x0, ceil_y), Pos2::new(x1, ceil_y)], ceil_stroke);
    let guard_y = g.y_of(ceiling_db - guard_db);
    let dash = Stroke::new(
        1.0_f32,
        tone(
            ui,
            Color32::from_rgb(240, 182, 92),
            Color32::from_rgb(190, 130, 20),
        ),
    );
    let mut x = x0;
    while x < x1 {
        p.line_segment(
            [Pos2::new(x, guard_y), Pos2::new((x + 3.0).min(x1), guard_y)],
            dash,
        );
        x += 6.0;
    }

    // Ceiling triangles: the drag handle for the one number the rack exists to
    // hold. Both rails carry one so the handle sits beside whichever bank the
    // eye is on.
    let tri_col = tone(ui, Color32::from_gray(240), Color32::from_gray(20));
    let left_c = Pos2::new(g.input[0].left() - 6.0, ceil_y);
    let right_c = Pos2::new(
        g.output.last().map_or(g.reduction.right(), |r| r.right()) + 6.0,
        ceil_y,
    );
    p.add(Shape::convex_polygon(
        vec![
            Pos2::new(left_c.x - 3.0, left_c.y - 5.0),
            Pos2::new(left_c.x + 3.0, left_c.y),
            Pos2::new(left_c.x - 3.0, left_c.y + 5.0),
        ],
        tri_col,
        Stroke::NONE,
    ));
    p.add(Shape::convex_polygon(
        vec![
            Pos2::new(right_c.x + 3.0, right_c.y - 5.0),
            Pos2::new(right_c.x - 3.0, right_c.y),
            Pos2::new(right_c.x + 3.0, right_c.y + 5.0),
        ],
        tri_col,
        Stroke::NONE,
    ));
    let hint = "True-peak ceiling — drag up or down. The dashed line below it is \
                the guard the limiter aims for.";
    for (name, c) in [("rack_ceil_left", left_c), ("rack_ceil_right", right_c)] {
        let hit = Rect::from_center_size(c, Vec2::new(14.0, 14.0));
        let r = ui
            .interact(hit, ui.id().with(name), Sense::drag())
            .on_hover_text(hint);
        if r.dragged()
            && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
        {
            reply.ceiling_db = Some(g.db_at(pos.y).clamp(-24.0, 0.0));
        }
    }

    if resp.clicked() {
        reply.reset = true;
    }
    reply
}

#[cfg(test)]
mod tests {
    use super::*;
    use abras_core::meter::{IN_LABELS, OUT_LABELS, TOTAL};

    #[test]
    fn ten_meters_as_the_plugin_had_them() {
        assert_eq!(IN_LABELS.len() + OUT_LABELS.len(), TOTAL);
        assert_eq!(
            &IN_LABELS[..],
            [
                "In1 FL", "In2 FR", "In3 FC", "In4 LFE", "In5 BL", "In6 BR", "In7 SL", "In8 SR"
            ]
        );
        assert_eq!(&OUT_LABELS[..], ["OutL", "OutR"]);
    }

    #[test]
    fn db_grid_maps_to_the_meter_parameter_space() {
        // The strip must agree with the meters about where 0 and -60 sit, or the
        // bars and their own scale disagree.
        assert_eq!(db_to_param(0.0), 1.0);
        assert_eq!(db_to_param(-60.0), 0.0);
        assert_eq!(db_to_param(-30.0), 0.5);
        assert_eq!(db_to_param(-200.0), 0.0, "clamped at the floor");
        assert_eq!(db_to_param(6.0), 1.0, "and at full scale");
        for db in DB_LINES {
            let p = db_to_param(db);
            assert!((0.0..=1.0).contains(&p), "{db} dB -> {p}");
        }
    }

    fn rect(w: f32, h: f32) -> Rect {
        Rect::from_min_size(Pos2::new(0.0, 0.0), Vec2::new(w, h))
    }

    #[test]
    fn outputs_follow_the_inputs_across_a_bounded_split() {
        // The pair belongs on the right of the row but next to the inputs, not flung
        // to the far edge of a wide window where the two halves stop reading as one
        // meter.
        let g = Geometry::layout_slots(rect(1100.0, 220.0), IN_CHANNELS);
        let last_in = g.bar(IN_CHANNELS - 1);
        let first_out = g.bar(IN_CHANNELS);
        assert!(first_out.left() > last_in.right());
        assert!(
            first_out.left() - last_in.right() <= SPLIT,
            "the split grew to {} px",
            first_out.left() - last_in.right()
        );
        assert!(g.split_x > last_in.right() && g.split_x < first_out.left());
        assert_eq!(g.bar_x(0), g.in_x, "inputs start after the dB column");
        // The row is narrower than the card, and starts at its left edge (R7).
        // The bound grew with the 2x meter scale: ten 40 px bars plus the gaps
        // and the split.
        let row_w = g.row_right - g.row_left;
        assert!(
            row_w < 560.0,
            "the row should stay compact, it is {row_w} px"
        );
        assert!(
            (g.row_left - 6.0).abs() < 0.01,
            "the row must start at the card's left edge, not {0} px in",
            g.row_left - 6.0
        );
        assert!(
            g.row_right < 1100.0 - 6.0,
            "the slack belongs on the right: row ends at {}",
            g.row_right
        );
    }

    /// R7: with a wide window the whole row — dB scale, inputs, split, outputs —
    /// starts at the card's left edge. The old layout centred it, which left the
    /// left half of the card empty and pushed the limiter to the right.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_METER_CENTRED_ROW=1` restores the centred row
    /// and the left-edge assertions go red.
    #[test]
    fn meter_row_starts_at_the_card_left_edge() {
        for (w, slots) in [
            (1100.0f32, IN_CHANNELS),
            (1100.0, 18),
            (1100.0, abras_core::dsp::SLOTS),
            (240.0, IN_CHANNELS),
            (240.0, 18),
            (240.0, abras_core::dsp::SLOTS),
        ] {
            let g = Geometry::layout_slots(rect(w, 220.0), slots);
            assert!(
                (g.row_left - 6.0).abs() < 0.01,
                "{w} px card, {slots} slots: row starts at {}",
                g.row_left
            );
            assert!(
                g.row_right < w - 6.0,
                "{w} px card, {slots} slots: row ends at {}",
                g.row_right
            );
            // And the dB scale itself is the leftmost thing drawn.
            assert!(g.bar_x(0) > g.row_left + g.scale_w - 0.01);
        }
    }

    /// R7: the phase readout is plain text on the channel-label row beside the
    /// meter row — same bottom line as the track labels, no second framed window.
    /// It only exists when the card has the width for it.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_PHASE_ALWAYS=1` draws it regardless of room,
    /// and the narrow-card `None` assertion goes red.
    #[test]
    fn phase_readout_sits_on_the_label_row_beside_the_row() {
        let wide = Geometry::layout_slots(rect(1100.0, 220.0), IN_CHANNELS);
        let x = phase_text_x(&wide, rect(1100.0, 220.0)).expect("the wide card has room");
        assert!(
            (x - (wide.row_right + PHASE_TEXT_GAP)).abs() < 0.01,
            "phase text tracks the row's right edge: {x} vs {}",
            wide.row_right
        );
        assert!(
            x + PHASE_TEXT_W <= 1100.0 - 8.0,
            "and stays inside the card"
        );

        // An 18-slot order still fits at 1100 px: 1002 px row, 62 px readout.
        let tall = Geometry::layout_slots(rect(1100.0, 220.0), 18);
        assert!(
            phase_text_x(&tall, rect(1100.0, 220.0)).is_some(),
            "18 slots at 1100 px: row ends at {}",
            tall.row_right
        );

        // A squeezed 240 px card has no room beside the row; the readout is
        // dropped rather than drawn over the last output label.
        let narrow = Geometry::layout_slots(rect(240.0, 220.0), IN_CHANNELS);
        assert_eq!(phase_text_x(&narrow, rect(240.0, 220.0)), None);
    }

    /// R7: the card paints every slot count headlessly — the legacy eight, the
    /// 18 WFX positions, and the full 22-slot table — with the phase text on
    /// the label row and nothing panicking on the clipped path.
    #[test]
    fn the_meter_card_paints_eight_eighteen_and_twenty_two_slots_headlessly() {
        for slots in [
            &abras_core::mask::Slot::ALL_22[..IN_CHANNELS],
            &abras_core::mask::Slot::ALL_18[..],
            &abras_core::mask::Slot::ALL_22[..],
        ] {
            let meters = Meters::default();
            let levels = vec![
                abras_core::meter::PpmFollower::new(abras_core::meter::PPM_FLOOR_DB);
                abras_core::dsp::SLOTS
            ];
            egui::__run_test_ctx(|ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.set_width(1100.0);
                    let card = Card {
                        title: "test.wav",
                        status: "",
                        finished: false,
                        selected: false,
                    };
                    let _ = meter_card(ui, &meters, &levels, slots, &card, 200.0);
                });
            });
        }
    }

    #[test]
    fn a_small_window_gets_a_card_not_an_overlap() {
        // 640x120 is a plausible small laptop window. Ten meters plus a split still
        // have to fit without bars landing on each other.
        let g = Geometry::layout_slots(rect(640.0, 120.0), IN_CHANNELS);
        for i in 1..TOTAL {
            assert!(
                g.bar(i).left() >= g.bar(i - 1).right(),
                "bar {i} overlaps bar {}: {:?} {:?}",
                i - 1,
                g.bar(i - 1),
                g.bar(i)
            );
        }
        for i in 0..TOTAL {
            let b = g.bar(i);
            assert!(
                b.left() >= 0.0 && b.right() <= 640.0,
                "bar {i} leaves the card: {b:?}"
            );
            assert!(
                b.top() >= 0.0 && b.bottom() <= 120.0,
                "bar {i} leaves the card: {b:?}"
            );
            assert!(
                b.width() > 0.0 && b.height() > 8.0,
                "bar {i} is unusable: {b:?}"
            );
        }
        assert!(g.bar(IN_CHANNELS).left() > g.bar(IN_CHANNELS - 1).right());
    }

    /// An 18-slot card keeps the same one-row layout: no overlap, inside the
    /// card, and the outputs still follow the last input.
    #[test]
    fn eighteen_inputs_keep_one_readable_row() {
        let g = Geometry::layout_slots(rect(1100.0, 220.0), 18);
        assert_eq!(g.in_count, 18);
        for i in 1..18 + OUT_CHANNELS {
            assert!(
                g.bar(i).left() >= g.bar(i - 1).right(),
                "bar {i} overlaps bar {}: {:?} {:?}",
                i - 1,
                g.bar(i - 1),
                g.bar(i)
            );
        }
        for i in 0..18 + OUT_CHANNELS {
            let b = g.bar(i);
            assert!(b.left() >= 0.0 && b.right() <= 1100.0, "bar {i}: {b:?}");
            assert!(b.width() > 0.0, "bar {i} has no width: {b:?}");
        }
        assert!(g.bar(18).left() > g.bar(17).right());
    }

    #[test]
    fn bars_stay_thin_and_packed_however_big_the_window() {
        // The complaint this answers: bars that grew with the window until ten of
        // them were swatches with a fader's worth of air between them.
        let big = Geometry::layout_slots(rect(2400.0, 260.0), IN_CHANNELS);
        assert!(big.bar_w <= BAR_MAX, "{} px bar", big.bar_w);
        assert!(big.gap <= GAP_MAX, "{} px gap", big.gap);
        // The bound grew with the 2x meter scale: ten 40 px bars, their gaps,
        // the split, and the dB column.
        assert!(big.row_right - big.row_left < 560.0);
        // Height, not width, is what a taller window buys — that is the axis a level
        // is read on.
        let short = Geometry::layout_slots(rect(2400.0, 120.0), IN_CHANNELS);
        assert!(big.bar_height() > short.bar_height());
        // 560 px is already enough for the full-size row, so it stays at the cap.
        let mid = Geometry::layout_slots(rect(560.0, 140.0), IN_CHANNELS);
        assert_eq!(
            mid.bar_w, BAR_MAX,
            "{} px should fit the row at full size",
            560
        );
        // A genuinely tight window squeezes the bars, not the split between groups.
        let tight = Geometry::layout_slots(rect(240.0, 140.0), IN_CHANNELS);
        assert!(
            tight.bar_w < BAR_MAX,
            "tight bars should shrink: {}",
            tight.bar_w
        );
        let last_in = tight.bar(IN_CHANNELS - 1);
        assert!(
            tight.bar(IN_CHANNELS).left() - last_in.right() >= 8.0,
            "the split must survive a squeeze"
        );
        for i in 1..TOTAL {
            assert!(tight.bar(i).left() >= tight.bar(i - 1).right());
        }
    }

    #[test]
    fn unescape_mount_decodes_the_kernels_escapes() {
        // The kernel writes a space in a mount point as \040. A USB stick called
        // "My Music" is the ordinary case, not a curiosity.
        assert_eq!(unescape_mount("/mnt/My\\040Music"), "/mnt/My Music");
        assert_eq!(
            unescape_mount("/run/media/u/Disk\\0111"),
            "/run/media/u/Disk\t1"
        );
        assert_eq!(unescape_mount("/mnt/back\\134slash"), "/mnt/back\\slash");
        assert_eq!(unescape_mount("/plain"), "/plain");
        // An unknown sequence must not eat characters.
        assert_eq!(unescape_mount("/x\\999y"), "/x\\999y");
    }

    /// The boot partition and the scratch filesystems are not places a library lives.
    ///
    /// Written as mountinfo rather than as calls to `show_mount` because the point is the
    /// list a person sees: `/boot` as vfat and `/tmp` as ext4 pass every filesystem test
    /// there is, which is how they ended up as buttons on a real machine.
    #[test]
    fn the_scratch_mounts_are_not_shortcuts() {
        let text = "\
1 1 0:1 / / rw,relatime - f2fs /dev/sda1
2 1 0:2 / /boot rw,relatime - vfat /dev/nvme0n1p1
3 1 0:3 / /boot/efi rw,relatime - vfat /dev/nvme0n1p12
4 1 0:4 / /tmp rw,relatime - ext4 /dev/sda3
5 1 0:5 / /tmp/build rw,relatime - ext4 /dev/sda3
6 1 0:6 / /var/tmp rw,relatime - ext4 /dev/sda4
7 1 0:7 / /run/media/sanjxz/data rw,relatime - f2fs /dev/sdb1
8 1 0:8 / /mnt/aosp rw,relatime - ext4 /dev/sdc1
";
        let mut got: Vec<String> = parse_mountinfo_with(text, |_| true)
            .into_iter()
            .map(|m| m.path.display().to_string())
            .collect();
        got.sort();
        assert_eq!(
            got,
            ["/", "/mnt/aosp", "/run/media/sanjxz/data"],
            "a scratch mount is still taking a button"
        );
    }

    /// The order the picker draws, without a filesystem to write timestamps onto.
    #[test]
    fn the_picker_sorts_by_date_and_keeps_folders_first() {
        use std::time::Duration;
        let older = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(1_000);
        let newer = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(9_000);
        let entry = |n: &str,
                     is_dir: bool,
                     modified: Option<std::time::SystemTime>,
                     created: Option<std::time::SystemTime>| Entry {
            path: PathBuf::from(n),
            fold: n.to_lowercase(),
            is_dir,
            modified,
            created,
        };
        let mut b = Browser {
            sort: Sort::Modified,
            listing: vec![
                entry("old.mp3", false, Some(older), Some(older)),
                entry("new.mp3", false, Some(newer), Some(newer)),
                entry("zoo", true, Some(newer), Some(newer)),
                entry("nodate.mp3", false, None, None),
            ],
            ..Browser::default()
        };
        let names = |b: &Browser| -> Vec<String> {
            b.entries
                .iter()
                .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
                .collect()
        };

        // Folders first, then newest to oldest, and an entry the filesystem would not
        // date last rather than first: "no date" is a fact about the filesystem.
        b.sort = Sort::Modified;
        b.resort();
        assert_eq!(names(&b), ["zoo", "new.mp3", "old.mp3", "nodate.mp3"]);

        // Birth time where there is one; the modified date is the honest answer where
        // there is not, and the order must not shuffle when that happens.
        for e in b.listing.iter_mut() {
            e.created = None;
        }
        b.sort = Sort::Created;
        b.resort();
        assert_eq!(names(&b), ["zoo", "new.mp3", "old.mp3", "nodate.mp3"]);

        // And the name order is the one the list had before dates existed: folders first,
        // then A to Z.
        b.sort = Sort::Name;
        b.resort();
        assert_eq!(
            names(&b),
            ["zoo", "new.mp3", "nodate.mp3", "old.mp3"],
            "the default order changed"
        );
    }

    #[test]
    fn mount_labels_name_volumes_not_paths() {
        assert_eq!(mount_label("/run/media/sanjxz/SANDISK"), "SANDISK");
        assert_eq!(mount_label("/mnt/nas"), "nas");
        assert_eq!(mount_label("/"), "root");
        assert_eq!(mount_label("/data/music"), "music");
    }

    #[test]
    fn mountinfo_keeps_media_and_drives_and_drops_plumbing() {
        // A trimmed real mountinfo: the interesting four, plus the noise a desktop
        // actually has hundreds of.
        let text = "\
18 25 8:1 / / rw,relatime - ext4 /dev/sda1 rw
19 18 8:2 / /boot rw,relatime - vfat /dev/sda2 rw
20 18 0:45 / /sys rw,nosuid - sysfs sysfs rw
21 18 0:46 / /run rw,nosuid,nodev - tmpfs tmpfs rw
22 18 0:61 / /snap/bare/5 ro - squashfs /dev/loop6 ro
23 18 0:70 / /var/lib/docker/overlay2/x/merged rw - overlay overlay rw
24 18 0:80 / /run/user/1000/doc rw - fuse.portal portal rw
25 18 8:33 / /run/media/sanjxz/SANDISK rw,nosuid - vfat /dev/sdb1 rw,uid=1000
26 18 8:49 / /mnt/My\\040Music rw - ext4 /dev/sdc1 rw
27 18 0:99 / /mnt/gone rw - ext4 /dev/sdd1 rw
28 18 0:33 / /run/user/1000/gvfs rw - fuse.gvfsd-fuse gvfsd-fuse rw
7 18 0:40 / /mnt/nas rw - cifs //server/music rw
";
        // "gone" is listed but no longer reachable — an unmounted stick the kernel
        // still remembers would open as an empty folder.
        let got = parse_mountinfo_with(text, |p| p.to_string_lossy() != "/mnt/gone");
        let labels: Vec<&str> = got.iter().map(|m| m.label.as_str()).collect();
        // Alphabetical and case-insensitive, because buttons that reorder themselves
        // between clicks are unreadable. `/boot` used to be in this list on the reasoning
        // that a real partition on a real disk deserves a shortcut; it does not. It holds
        // kernels and an initramfs, it is the first button a person who is looking for
        // music has to ignore, and the path is still typeable.
        assert_eq!(
            labels,
            vec!["My Music", "nas · music", "root", "SANDISK"],
            "got {got:?}"
        );
        // Root is named usefully, the escaped path survived, and the network share
        // says where it comes from.
        let by_label = |l: &str| got.iter().find(|m| m.label == l).unwrap();
        assert_eq!(by_label("My Music").path, PathBuf::from("/mnt/My Music"));
        assert_eq!(by_label("SANDISK").fstype, "vfat");
        assert_eq!(by_label("root").path, PathBuf::from("/"));
        assert_eq!(by_label("nas · music").fstype, "cifs");
        // Exact paths, because `/run/media/…` must survive while `/run` and
        // `/run/user/…` must not — a prefix test on "/run" would fail for the stick.
        for junk in [
            "/snap/bare/5",
            "/var/lib/docker/overlay2/x/merged",
            "/sys",
            "/run",
            "/run/user/1000/doc",
            "/run/user/1000/gvfs",
            "/mnt/gone",
        ] {
            assert!(
                !got.iter().any(|m| m.path == Path::new(junk)),
                "{junk} should be filtered out"
            );
        }
    }

    #[test]
    fn a_machine_with_no_mounts_is_not_an_error() {
        // An unreadable or empty mountinfo means no buttons, not a broken browser.
        assert!(parse_mountinfo_with("", |_| true).is_empty());
        assert!(parse_mountinfo_with("garbage without fields\n", |_| true).is_empty());
        // A line missing the "-" separator is skipped rather than mis-parsed.
        assert!(parse_mountinfo_with("1 2 3:4 / /x rw -", |_| true).is_empty());
    }

    #[test]
    fn bars_are_labelled_with_the_short_names() {
        // 20 px of bar cannot hold "In3 FC", and the full slot names are in the queue
        // table and the group headings.
        assert_eq!(SHORT_LABELS.len(), TOTAL);
        assert_eq!(
            SHORT_LABELS[..8],
            ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"]
        );
        assert_eq!(SHORT_LABELS[IN_CHANNELS..], ["L", "R"]);
    }

    #[test]
    fn short_path_elides_the_middle_not_the_end() {
        let p = Path::new("/music/Artists/Album/Very Long Track Name.flac");
        let s = short_path(p, 20);
        assert!(s.contains('…'), "{s}");
        assert!(
            s.ends_with("Name.flac"),
            "the tail is what identifies it: {s}"
        );
        assert!(s.chars().count() <= 21);
        assert_eq!(short_path(Path::new("/a.flac"), 40), "/a.flac");
    }

    #[test]
    fn browser_lists_a_real_directory() {
        let mut b = Browser {
            mode: Mode::Dir,
            filter_audio: false,
            path: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            ..Default::default()
        };
        b.entries.clear();
        b.refresh();
        assert!(
            b.entries
                .iter()
                .any(|p| p.file_name() == Some(std::ffi::OsStr::new("src"))),
            "the crate's own src dir should be listed"
        );
        // Audio filtering must actually filter: this folder holds .rs files only.
        // Folders stay listed whatever the mode — without them there is no way to
        // navigate to the folder that does hold audio.
        b.filter_audio = true;
        b.mode = Mode::AudioFile;
        b.entries.clear();
        b.entries_for = PathBuf::new();
        b.refresh();
        let stray: Vec<_> = b
            .entries
            .iter()
            .filter(|p| !p.is_dir() && !batch::looks_like_audio(p))
            .collect();
        assert!(stray.is_empty(), "audio-only mode listed {stray:?}");
        assert!(
            b.entries.iter().any(|p| p.is_dir()),
            "a picker that cannot navigate is not a picker"
        );
    }

    #[test]
    fn unreadable_folder_reports_instead_of_panicking() {
        let mut b = Browser {
            path: PathBuf::from("/definitely/not/here"),
            ..Default::default()
        };
        b.entries.clear();
        b.entries_for = PathBuf::new();
        b.refresh();
        assert!(b.entries.is_empty());
        assert!(
            b.message.is_some(),
            "the user needs to know why it is empty"
        );
    }

    #[test]
    fn clean_pasted_path_strips_quotes_and_whitespace() {
        assert_eq!(
            clean_pasted_path("  \"/music/Spatial 7.1/track.mka\"  "),
            PathBuf::from("/music/Spatial 7.1/track.mka")
        );
        assert_eq!(
            clean_pasted_path("'C:\\Audio\\My Mix.wav'"),
            PathBuf::from("C:\\Audio\\My Mix.wav")
        );
        assert_eq!(
            clean_pasted_path("/plain/path/file.flac"),
            PathBuf::from("/plain/path/file.flac")
        );
    }

    #[test]
    fn browser_refresh_does_not_clobber_edited_path_text() {
        let mut b = Browser {
            mode: Mode::Dir,
            filter_audio: false,
            path: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            ..Default::default()
        };
        b.refresh();
        let pasted = "/custom/pasted/path".to_string();
        b.path_text = pasted.clone();
        // Calling refresh on subsequent frames while cached must leave the
        // user's edited/pasted address bar text untouched.
        b.refresh();
        assert_eq!(b.path_text, pasted);
    }

    /// A failed reload must not leave the previous folder's rows on screen: the
    /// list draws from `listing`, but clicks are applied by index into `entries`,
    /// so a stale row index would index an emptied vector and panic.
    #[test]
    fn a_failed_reload_drops_the_previous_listing_instead_of_mixing_folders() {
        let mut b = Browser {
            mode: Mode::Dir,
            filter_audio: false,
            path: PathBuf::from(env!("CARGO_MANIFEST_DIR")),
            ..Default::default()
        };
        b.refresh();
        assert!(
            !b.entries.is_empty(),
            "the crate folder must list something"
        );
        b.goto(PathBuf::from("/definitely/not/here"));
        assert!(b.entries.is_empty());
        assert!(
            b.listing.is_empty(),
            "{} stale row(s) from the previous folder survived the failed load",
            b.listing.len()
        );
        assert!(
            b.message.is_some(),
            "the user needs to know why it is empty"
        );
    }

    /// An error from one folder must not outlive a successful navigation to
    /// another: the message names a path that is no longer on screen.
    #[test]
    fn a_successful_navigation_clears_an_earlier_read_error() {
        let mut b = Browser {
            mode: Mode::Dir,
            filter_audio: false,
            path: PathBuf::from("/definitely/not/here"),
            ..Default::default()
        };
        b.refresh();
        assert!(b.message.is_some());
        b.goto(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        assert!(
            b.message.is_none(),
            "the old read error outlived the navigation: {:?}",
            b.message
        );
    }

    /// The rack's level scale: +6 dBTP at the top rail, -36 at the bottom, and
    /// the inverse returns the value it was given. The +0..+6 overs are the
    /// reason the scale does not stop at full scale.
    #[test]
    fn rack_level_scale_runs_plus6_to_minus36_and_inverts_cleanly() {
        let g = RackGeometry::layout_banks(rect(900.0, 200.0), 2, 2, 26.0);
        assert!((g.y_of(6.0) - g.top).abs() < 1e-4);
        assert!((g.y_of(-36.0) - g.bottom).abs() < 1e-4);
        // Monotone: a louder level sits higher on the face.
        assert!(g.y_of(3.0) < g.y_of(0.0));
        assert!(g.y_of(0.0) < g.y_of(-6.0));
        for db in [-30.0, -18.0, -6.0, 0.0, 4.5] {
            assert!(
                (g.db_at(g.y_of(db)) - db).abs() < 1e-3,
                "{db} dB round trip: {}",
                g.db_at(g.y_of(db))
            );
        }
        // 0 dBTP sits above the midline: the overs live above it.
        assert!(g.y_of(0.0) < (g.top + g.bottom) / 2.0);
    }

    /// The reduction scale is inverted: 0 dB of attenuation at the top, 12 dB
    /// at the bottom, halfway at 6.
    #[test]
    fn reduction_scale_is_inverted_with_zero_at_the_top() {
        let g = RackGeometry::layout_banks(rect(900.0, 200.0), 2, 2, 26.0);
        assert!((g.gr_y_of(0.0) - g.top).abs() < 1e-4);
        assert!((g.gr_y_of(12.0) - g.bottom).abs() < 1e-4);
        assert!((g.gr_y_of(6.0) - (g.top + g.bottom) / 2.0).abs() < 1e-4);
    }

    /// The three banks read left to right without touching, and the rails stay
    /// outside them: overlapping lanes would paint one bank over another's LEDs.
    #[test]
    fn rack_banks_are_ordered_without_overlapping() {
        let g = RackGeometry::layout_banks(rect(900.0, 200.0), 2, 2, 26.0);
        assert!(g.scale_left.right() <= g.input[0].left());
        assert!(g.input.last().unwrap().right() < g.reduction.left());
        assert!(g.reduction.right() < g.output[0].left());
        assert!(g.output.last().unwrap().right() <= g.scale_right.left());
        for lane in g.input.iter().chain(&g.output) {
            assert!(lane.top() >= g.top - 1e-4 && lane.bottom() <= g.bottom + 1e-4);
            assert!(lane.width() > 0.0);
        }
        assert!(g.reduction.top() >= g.top - 1e-4 && g.reduction.bottom() <= g.bottom + 1e-4);
    }

    /// Eight render channels get eight input and eight output lanes, all ordered
    /// and inside the rack; the reduction bank stays one lane.
    #[test]
    fn rack_lays_out_one_lane_per_render_channel() {
        let r = rect(1200.0, 200.0);
        let g = RackGeometry::layout_banks(r, 8, 8, 26.0);
        assert_eq!(g.input.len(), 8);
        assert_eq!(g.output.len(), 8);
        assert!(g.scale_left.right() <= g.input[0].left());
        assert!(g.input.last().unwrap().right() < g.reduction.left());
        assert!(g.reduction.right() < g.output[0].left());
        assert!(g.output.last().unwrap().right() <= g.scale_right.left());
        for pair in g.input.windows(2) {
            assert!(pair[0].right() < pair[1].left(), "input lanes overlap");
        }
        for pair in g.output.windows(2) {
            assert!(pair[0].right() < pair[1].left(), "output lanes overlap");
        }
        for lane in g.input.iter().chain(&g.output) {
            assert!(lane.left() >= r.left() && lane.right() <= r.right());
        }
    }

    /// Lane labels come from the engine's render order, not from a hand-written
    /// pair: an 8-channel render must read 7.1, a 7.1.4 render its height
    /// speakers, and an order the engine does not name must read as numbers.
    #[test]
    fn rack_labels_follow_the_render_channel_order() {
        assert_eq!(rack_channel_labels(2), ["FL", "FR"]);
        assert_eq!(
            rack_channel_labels(6),
            ["FL", "FR", "FC", "LFE", "BL", "BR"]
        );
        assert_eq!(
            rack_channel_labels(8),
            ["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"]
        );
        assert_eq!(
            rack_channel_labels(12),
            [
                "FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR"
            ]
        );
        let sixteen = rack_channel_labels(16);
        assert_eq!(sixteen.len(), 16);
        assert_eq!(sixteen[0], "FL");
        assert_eq!(sixteen[15], "TBR");
        // The full 22-slot table ends with the four BS.2051 extensions, in
        // slot order: FWL FWR TSL TSR.
        let full = rack_channel_labels(22);
        assert_eq!(full.len(), 22);
        assert_eq!(&full[..4], ["FL", "FR", "FC", "LFE"]);
        assert_eq!(&full[18..], ["FWL", "FWR", "TSL", "TSR"]);
        assert_eq!(rack_channel_labels(4), ["1", "2", "3", "4"]);
        assert_eq!(
            rack_channel_labels(23),
            (1..=23).map(|c| c.to_string()).collect::<Vec<_>>(),
            "a count past the slot table falls back to numbers"
        );
    }

    /// The LED scale the cards and the rack share: +6 dBTP at the top, -36 at
    /// the bottom, exactly 28 segments, and +0..+6 visible above full scale.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_RACK_ZERO_TOP=1` ends the scale at 0 dBFS and
    /// the "+6 sits above 0" assertion goes red.
    #[test]
    fn led_scale_spans_28_segments_and_keeps_the_overs_visible() {
        assert_eq!(((RACK_MAX_DB - RACK_MIN_DB) / RACK_LED_DB) as usize, 28);
        assert_eq!(level_fraction(RACK_MAX_DB), 1.0);
        assert_eq!(level_fraction(RACK_MIN_DB), 0.0);
        assert_eq!(level_fraction(9.0), 1.0, "overs above +6 clamp at the top");
        assert_eq!(level_fraction(-40.0), 0.0, "below -36 rests at the floor");
        assert!(level_fraction(0.0) > level_fraction(-6.0));
        assert!(level_fraction(6.0) > level_fraction(0.0), "+6 sits above 0");
    }

    /// A source hotter than 0 dBFS is red on the rack, not invisible: the red
    /// zone starts at the operator's ceiling, and +3 dBTP is inside it.
    #[test]
    fn rack_leds_colour_above_zero_db_by_the_ceiling() {
        assert_eq!(rack_led_zone(3.0, -1.0), LedZone::Red);
        assert_eq!(rack_led_zone(0.0, -1.0), LedZone::Red);
        assert_eq!(rack_led_zone(-1.5, -1.0), LedZone::Amber);
        assert_eq!(rack_led_zone(-24.0, -1.0), LedZone::Green);
        assert_eq!(rack_led_zone(6.0, 6.0), LedZone::Red);
        assert!(level_fraction(3.0) > level_fraction(0.0));
        assert!(level_fraction(12.0) >= level_fraction(6.0));
    }

    /// A window too narrow for the full-size rack still keeps every lane inside
    /// its allocation instead of growing past the rails.
    #[test]
    fn a_narrow_rack_keeps_its_lanes_inside_the_allocation() {
        let r = rect(320.0, 140.0);
        let g = RackGeometry::layout_banks(r, 2, 2, 26.0);
        assert!(g.input[0].left() >= r.left());
        assert!(g.output.last().unwrap().right() <= r.right());
        assert!(g.bottom > g.top);
    }

    /// The rack renders headlessly with an eight-channel reading: every lane is
    /// painted, and a drag/click free run still returns the default reply.
    #[test]
    fn the_rack_paints_every_channel_headlessly() {
        use abras_core::meter::{LimiterChannel, LimiterDisplay, LimiterReading};
        let mut display = LimiterDisplay::default();
        let mut reading = LimiterReading {
            blocks: 1,
            ..LimiterReading::default()
        };
        for c in 0..8 {
            let v = 0.05 * (c + 1) as f32;
            reading.channels.push(LimiterChannel {
                pre_tp_lin: v,
                gr_db: c as f32,
                post_tp_lin: v * 0.5,
            });
        }
        display.consume(&reading, 1.0 / 60.0);
        assert_eq!(display.channel_count(), 8);
        let mut reply = RackReply::default();
        egui::__run_test_ctx(|ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                reply = limiter_rack(ui, &display, -1.0, 0.5, 176.0);
            });
        });
        assert!(reply.ceiling_db.is_none());
        assert!(!reply.reset);
    }

    /// The end-to-end acceptance the synthetic eight-lane reading cannot give:
    /// a 12-channel render through the real core pre-chain reaches the rack
    /// with one lane per render channel. The loud lanes take reduction on their
    /// own; the quiet lanes stay untouched, so no gain leaked across channels.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_RACK_STEREO_ONLY=1` forces the rack's lane
    /// count back to the historical two, so `rack_limiter_lanes` and the
    /// geometry assertions red. The core-side legs cannot witness this test:
    /// the GUI target links `abras-core` as a dependency, where their
    /// `cfg(test)` bodies are compiled out and the stubs return `false`.
    #[test]
    fn the_rack_paints_every_lane_of_a_twelve_channel_render() {
        use abras_core::meter::{LimiterDisplay, LimiterMeters};
        use abras_core::pipeline::PreviewChain;
        use abras_core::stages::RenderCfg;

        const RATE: u32 = 48_000;
        const CHANNELS: usize = 12;
        const BLOCK: usize = 512;
        const BLOCKS: usize = 12;
        const FRAMES: usize = BLOCK * BLOCKS;
        const LOUD: [usize; 4] = [0, 3, 7, 11];

        let mut cfg = RenderCfg::with_defaults();
        cfg.limiter.enable = true;
        cfg.limiter.ceiling_db = -1.0;
        cfg.limiter.link_transient = 0.0;
        cfg.limiter.link_release = 0.0;
        cfg.dc_block = false;
        cfg.output_gain_db = 0.0;

        let mut chain = PreviewChain::with_channels(&cfg, RATE, true, CHANNELS);
        assert_eq!(chain.channels(), CHANNELS);

        let mut chans: Vec<Vec<f64>> = (0..CHANNELS)
            .map(|c| {
                let amp = if LOUD.contains(&c) { 1.2 } else { 0.05 };
                let hz = 500.0 + 37.0 * c as f64;
                (0..FRAMES)
                    .map(|i| {
                        amp * (2.0 * std::f64::consts::PI * hz * i as f64 / f64::from(RATE)).sin()
                    })
                    .collect()
            })
            .collect();

        let meters = LimiterMeters::default();
        let mut i = 0;
        while i < FRAMES {
            let end = (i + BLOCK).min(FRAMES);
            {
                let mut planar: Vec<&mut [f64]> =
                    chans.iter_mut().map(|c| &mut c[i..end]).collect();
                chain.process_planar(&mut planar);
            }
            let limiter = chain.limiter().expect("the limiter is on");
            meters.observe(
                limiter.block_pre_tp_lin(),
                limiter.block_gr_db(),
                limiter.block_post_tp_lin(),
            );
            i = end;
        }

        let reading = meters.take();
        assert_eq!(reading.channels.len(), CHANNELS);
        for (c, lane) in reading.channels.iter().enumerate() {
            if LOUD.contains(&c) {
                assert!(
                    lane.gr_db > 0.0,
                    "loud channel {c} took no reduction: {:.3} dB",
                    lane.gr_db
                );
            } else {
                assert_eq!(
                    lane.gr_db, 0.0,
                    "quiet channel {c} was reduced: gain leaked across channels"
                );
            }
        }
        eprintln!(
            "per-lane GR: {:?}",
            reading
                .channels
                .iter()
                .map(|lane| lane.gr_db)
                .collect::<Vec<_>>()
        );

        let mut display = LimiterDisplay::default();
        display.consume(&reading, 1.0 / 60.0);
        assert_eq!(display.channel_count(), CHANNELS);
        assert_eq!(
            rack_limiter_lanes(&display),
            CHANNELS,
            "the rack must paint one lane per telemetry channel"
        );
        let geometry = RackGeometry::layout_banks(
            rect(1200.0, 220.0),
            rack_limiter_lanes(&display),
            rack_limiter_lanes(&display),
            26.0,
        );
        assert_eq!(geometry.input.len(), CHANNELS);
        assert_eq!(geometry.output.len(), CHANNELS);

        let mut reply = RackReply::default();
        egui::__run_test_ctx(|ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                reply = limiter_rack(ui, &display, -1.0, 0.5, 176.0);
            });
        });
        assert!(reply.ceiling_db.is_none());
        assert!(!reply.reset);
    }

    /// A display that has consumed no reading must not print its latches as
    /// numbers: an unmeasured peak is unavailable, not 0 dBTP, and a maximum
    /// reduction of 0.0 would be indistinguishable from "nothing was reduced".
    /// Sabotage: `ABRAS_SABOTAGE_RACK_READOUT_ZERO=1` prints +0.0 dBTP / 0.0 dB
    /// for the missing latches, and this test goes red.
    #[test]
    fn an_unread_rack_strip_says_unavailable_not_zero() {
        let display = abras_core::meter::LimiterDisplay::default();
        assert_eq!(rack_pre_text(&display), "PRE —");
        assert_eq!(rack_post_text(&display), "POST —");
        assert_eq!(rack_gr_text(&display), "MAX GR —");
        assert!(!rack_has_reading(&display));
    }

    /// The strip prints the numbers the live display actually carries: the
    /// latched true peaks and the held maximum reduction, each with its unit.
    #[test]
    fn a_read_rack_strip_prints_its_peaks_and_max_reduction() {
        use abras_core::meter::{LimiterChannel, LimiterDisplay, LimiterReading};
        let mut display = LimiterDisplay::default();
        let reading = LimiterReading {
            blocks: 1,
            channels: vec![LimiterChannel {
                pre_tp_lin: 0.5,
                gr_db: 2.5,
                post_tp_lin: 0.25,
            }],
            ..LimiterReading::default()
        };
        display.consume(&reading, 1.0 / 60.0);
        assert_eq!(rack_pre_text(&display), "PRE -6.0 dBTP");
        assert_eq!(rack_post_text(&display), "POST -12.0 dBTP");
        assert_eq!(rack_gr_text(&display), "MAX GR 2.5 dB");
        assert!(rack_has_reading(&display));
    }

    /// The pre-limiter bank's colour is a dark red in both themes, outside the
    /// level ramp: a lit source lane must not read as a level zone, and must be
    /// darker than the ramp's red, which means "the limiter failed".
    /// Sabotage: `ABRAS_SABOTAGE_RACK_PRE_LIMIT_COLOR=1` returns the ramp's
    /// amber, and the red-dominance assertion goes red.
    #[test]
    fn the_pre_limit_signal_is_dark_red_away_from_the_level_ramp() {
        for dark_mode in [true, false] {
            let c = pre_limit_led_color(dark_mode);
            let (r, g, b) = (c.r() as i32, c.g() as i32, c.b() as i32);
            assert!(
                r > g + 40 && r > b + 40,
                "dark_mode={dark_mode}: {c:?} is not red-dominant"
            );
            assert!(
                (90..=170).contains(&r),
                "dark_mode={dark_mode}: {c:?} is not dark red"
            );
            assert!(
                g < 60 && b < 60,
                "dark_mode={dark_mode}: {c:?} carries too much non-red light"
            );
        }
        assert_ne!(
            pre_limit_led_color(true),
            Color32::from_rgb(222, 84, 66),
            "the failure red is the level ramp's, not the source's"
        );
    }

    /// A bed rack carries exactly the layout's slots: 7.1.4 is twelve input
    /// lanes, the WFX 9.1.6 bed sixteen, the BS.2051 9.1.6 bed its own sixteen
    /// (with the four extension names, not FLC/FRC/TFC/TBC), and the full
    /// 22-slot table all 22 — while the master bank stays the two-channel
    /// float-to-int stage.
    #[test]
    fn the_bed_rack_lays_out_one_lane_per_layout_slot() {
        use abras_core::dsp::{MASK_7_1_4, MASK_9_1_6, MASK_9_1_6_BS2051};
        use abras_core::mask::Slot;
        for (mask, n) in [
            (MASK_7_1_4, 12usize),
            (MASK_9_1_6, 16),
            (MASK_9_1_6_BS2051, 16),
            (abras_core::dsp::MASK_ALL_SLOTS, 22),
        ] {
            let slots: Vec<Slot> = Slot::ALL_22
                .iter()
                .copied()
                .filter(|s| mask & s.bit() != 0)
                .collect();
            assert_eq!(slots.len(), n, "{mask:#x}: resolved slot count");
            let labels = bed_lane_labels(&slots);
            assert_eq!(labels.len(), n, "one label per slot");
            let r = rect(1200.0, 220.0);
            let g = RackGeometry::layout_banks(r, n, 2, 38.0);
            assert_eq!(g.input.len(), n, "{n}: one input lane per bed slot");
            assert_eq!(g.output.len(), 2, "the master bank stays stereo");
            assert!(g.input.last().unwrap().right() < g.reduction.left());
            assert!(g.reduction.right() < g.output[0].left());
            assert!(g.input[0].left() >= r.left(), "{n}: left rail inside");
            assert!(g.scale_right.right() <= r.right(), "{n}: right rail inside");
        }

        // The BS.2051 bed names the extension positions and never the WFX
        // substitutes: the rack must draw the resolved bed, not a renamed copy.
        let bs: Vec<Slot> = Slot::ALL_22
            .iter()
            .copied()
            .filter(|s| MASK_9_1_6_BS2051 & s.bit() != 0)
            .collect();
        let names = bed_lane_labels(&bs);
        for present in ["FWL", "FWR", "TSL", "TSR"] {
            assert!(names.iter().any(|n| n == present), "lost {present}");
        }
        for absent in ["FLC", "FRC", "TFC", "TBC"] {
            assert!(
                !names.iter().any(|n| n == absent),
                "the BS.2051 bed invented {absent}"
            );
        }
    }

    /// Every bed lane reads its own slot's follower, not a copied or silent
    /// one. Sabotage: `ABRAS_SABOTAGE_RACK_BED_FABRICATE=1` paints every lane at
    /// one fixed level, so the per-lane assertions go red.
    #[test]
    fn a_bed_lane_tracks_its_own_slot_level() {
        use abras_core::dsp::{MASK_7_1_4, SLOTS};
        use abras_core::mask::Slot;
        use abras_core::meter::{PPM_FLOOR_DB, PpmFollower};
        let slots: Vec<Slot> = Slot::ALL_18
            .iter()
            .copied()
            .filter(|s| MASK_7_1_4 & s.bit() != 0)
            .collect();
        let mut levels = vec![PpmFollower::new(PPM_FLOOR_DB); SLOTS];
        for (i, slot) in slots.iter().enumerate() {
            levels[slot.index()].update_db(-6.0 - 2.0 * i as f64, 0.0);
        }
        let lanes = bed_lane_levels(&levels, &slots);
        assert_eq!(lanes.len(), slots.len());
        for (i, (db, hold)) in lanes.iter().enumerate() {
            let want = -6.0 - 2.0 * i as f32;
            assert!(
                (db - want).abs() < 1e-3,
                "lane {i} paints {db} dB, not its slot's {want}"
            );
            assert!(
                (hold - want).abs() < 1e-3,
                "lane {i} hold is {hold} dB, not its slot's {want}"
            );
        }
    }

    /// A BS.2051 bed's last four lanes are the extension slots, and each reads
    /// its own follower at slot index 18..22 — the part of the table an 18-slot
    /// filter drops.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_RACK_BED_FABRICATE=1` paints every lane at one
    /// fixed value, so the per-lane assertions go red.
    #[test]
    fn a_bs2051_bed_lane_reads_its_extension_slot() {
        use abras_core::dsp::{MASK_9_1_6_BS2051, SLOTS};
        use abras_core::mask::Slot;
        use abras_core::meter::{PPM_FLOOR_DB, PpmFollower};

        let slots: Vec<Slot> = Slot::ALL_22
            .iter()
            .copied()
            .filter(|s| MASK_9_1_6_BS2051 & s.bit() != 0)
            .collect();
        assert_eq!(slots.len(), 16);
        let mut levels = vec![PpmFollower::new(PPM_FLOOR_DB); SLOTS];
        for (i, slot) in slots.iter().enumerate() {
            levels[slot.index()].update_db(-3.0 - 2.0 * i as f64, 0.0);
        }
        let lanes = bed_lane_levels(&levels, &slots);
        assert_eq!(lanes.len(), 16);
        for (i, (slot, (db, hold))) in slots.iter().zip(lanes.iter()).enumerate() {
            assert_eq!(*slot, Slot::ALL_22[slot.index()], "slot/index agree");
            let want = -3.0 - 2.0 * i as f32;
            assert!(
                (db - want).abs() < 1e-3,
                "{} paints {db} dB, not its slot's {want}",
                slot.name()
            );
            assert!(
                (hold - want).abs() < 1e-3,
                "{} hold is {hold} dB, not its slot's {want}",
                slot.name()
            );
        }
        let names: Vec<&str> = slots.iter().map(|s| s.name()).collect();
        assert_eq!(
            &names[12..],
            ["FWL", "FWR", "TSL", "TSR"],
            "the extension lanes are the last four, in slot order"
        );
    }

    /// A slot the card has not metered rests at the floor: silence is a real
    /// level, and a missing slot must not borrow a neighbour's.
    #[test]
    fn an_unmetered_bed_slot_rests_at_the_floor() {
        use abras_core::dsp::{MASK_7_1_4, SLOTS};
        use abras_core::mask::Slot;
        use abras_core::meter::{PPM_FLOOR_DB, PpmFollower};
        let slots: Vec<Slot> = Slot::ALL_18
            .iter()
            .copied()
            .filter(|s| MASK_7_1_4 & s.bit() != 0)
            .collect();
        let levels = vec![PpmFollower::new(PPM_FLOOR_DB); SLOTS];
        let lanes = bed_lane_levels(&levels, &slots);
        assert!(
            lanes
                .iter()
                .all(|(db, _)| ((*db as f64) - PPM_FLOOR_DB).abs() < 1e-3)
        );
    }

    /// The driver-calibration widget is self-contained: a paint-only frame does
    /// not edit the calibration, and the readout states the derived units.
    #[test]
    fn the_driver_calibration_widget_paints_and_reports_its_units() {
        let off = abras_core::transducer::TransducerCalibration::default();
        assert!(
            calibration_summary(&off).contains("off"),
            "disabled readout"
        );
        let mut cal = abras_core::transducer::TransducerCalibration {
            enabled: true,
            ..off
        };
        let summary = calibration_summary(&cal);
        assert!(summary.contains("dB SPL/V"), "{summary}");
        assert!(summary.contains("V peak at 0 dBFS"), "{summary}");
        egui::__run_test_ctx(|ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let changed = transducer_calibration(ui, &mut cal);
                assert!(!changed, "a paint-only frame must not edit the calibration");
            });
        });
        assert_eq!(
            cal,
            abras_core::transducer::TransducerCalibration {
                enabled: true,
                ..off
            }
        );
    }

    /// The bed rack paints headlessly at every layout width — the WFX beds,
    /// the BS.2051 bed with its extension lanes, and the full 22-slot table;
    /// the master bank stays two lanes and a click-free run returns the
    /// default reply.
    ///
    /// The lane list is the unit under test here; the lever that corrupts it
    /// (`ABRAS_SABOTAGE_RACK_WFX_ONLY=1`, which truncates `rack_slots` to the
    /// WFX eighteen) lives in `main.rs`, and its own test reds under it.
    #[test]
    fn the_bed_rack_paints_every_layout_width_headlessly() {
        use abras_core::dsp::{MASK_7_1_4, MASK_9_1_6, MASK_9_1_6_BS2051, SLOTS};
        use abras_core::mask::Slot;
        use abras_core::meter::{LimiterDisplay, PPM_FLOOR_DB, PpmFollower};
        let levels = vec![PpmFollower::new(PPM_FLOOR_DB); SLOTS];
        let display = LimiterDisplay::default();
        for mask in [
            MASK_7_1_4,
            MASK_9_1_6,
            MASK_9_1_6_BS2051,
            abras_core::dsp::MASK_ALL_SLOTS,
        ] {
            let slots: Vec<Slot> = Slot::ALL_22
                .iter()
                .copied()
                .filter(|s| mask & s.bit() != 0)
                .collect();
            assert!(
                slots.len() >= 12,
                "{mask:#x}: the rack fixture must stay multichannel"
            );
            egui::__run_test_ctx(|ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.set_width(1200.0);
                    let reply = limiter_bed_rack(ui, &display, &levels, &slots, -1.0, 0.5, 176.0);
                    assert!(reply.ceiling_db.is_none());
                    assert!(!reply.reset);
                });
            });
        }
    }
}

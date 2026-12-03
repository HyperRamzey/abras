//! `figures` — deterministic SVG figures from the validation CSVs.
//!
//! Two figures, both generated from measured result files and nothing else:
//!
//! * `bem_vs_hutubs.svg` — per-band shape RMS of the FMM-BEM HRTF against the
//!   HUTUBS pp1 measured and Mesh2HRTF-simulated sets. Source fields:
//!   `comparison, ear, band_hz, shape_rms_db` (plus `n` when present, for the
//!   direction count in the legend).
//! * `room_vs_openair.svg` — OpenAIR room T30 at 500 Hz, estimate against the
//!   published reference, with the ±5 % band lines and the outliers marked.
//!   Source fields: `room, band_hz, t30_s, reference_s, delta_pct`.
//!
//! The generator is std-only and deterministic: no timestamps, no hash-map
//! iteration, fixed decimal formatting. A CSV that is missing, empty, or lacks
//! a field the chart needs is an error naming the file and the field; it never
//! becomes an empty plot.
//!
//! Usage:
//! ```text
//! figures --hrtf PATH --room PATH [--out-dir DIR]
//! ```
//!
//! Both input CSVs are required arguments and no path is compiled in; a
//! missing one is an error naming the flag. `--out-dir` defaults to
//! `docs/figures/`. The embedded provenance cites each input by file name
//! only, so the SVG is independent of where the CSV happens to live.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub const HRTF_CSV_NAME: &str = "hrtf_results.csv";
pub const ROOM_CSV_NAME: &str = "room_t30.csv";
pub const DEFAULT_OUT_DIR: &str = "docs/figures";
pub const HRTF_SVG_NAME: &str = "bem_vs_hutubs.svg";
pub const ROOM_SVG_NAME: &str = "room_vs_openair.svg";

/// Fields the HRTF chart reads. `n` is read when present but is not required.
pub const HRTF_FIELDS: [&str; 4] = ["comparison", "ear", "band_hz", "shape_rms_db"];
/// Fields the room chart reads.
pub const ROOM_FIELDS: [&str; 5] = ["room", "band_hz", "t30_s", "reference_s", "delta_pct"];

// ============================================================================
// CSV reading
// ============================================================================

#[derive(Debug)]
struct CsvRow {
    /// 1-based line number in the source file, for error messages.
    line: usize,
    fields: Vec<String>,
}

#[derive(Debug)]
struct CsvTable {
    path: PathBuf,
    header: Vec<String>,
    rows: Vec<CsvRow>,
    comments: Vec<String>,
}

impl CsvTable {
    fn column(&self, role: &str, name: &str) -> Result<usize, String> {
        self.header
            .iter()
            .position(|h| h.trim() == name)
            .ok_or_else(|| {
                format!(
                    "{role} {}: missing field `{name}` (header: {})",
                    self.path.display(),
                    self.header.join(", ")
                )
            })
    }

    fn optional_column(&self, name: &str) -> Option<usize> {
        self.header.iter().position(|h| h.trim() == name)
    }
}

/// Split one CSV line, honoring double-quoted fields with `""` escapes.
fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if in_quotes && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => out.push(std::mem::take(&mut cur)),
            _ => cur.push(c),
        }
    }
    out.push(cur);
    out
}

fn read_csv(path: &Path, role: &str) -> Result<CsvTable, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("{role} {}: cannot read: {e}", path.display()))?;
    if text.trim().is_empty() {
        return Err(format!("{role} {}: empty file", path.display()));
    }
    let mut comments = Vec::new();
    let mut lines: Vec<(usize, &str)> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = raw.trim_end_matches('\r');
        if line.trim().is_empty() {
            continue;
        }
        if line.trim_start().starts_with('#') {
            comments.push(line.trim_start().to_string());
            continue;
        }
        lines.push((i + 1, line));
    }
    let Some((_header_line, header_text)) = lines.first().copied() else {
        return Err(format!(
            "{role} {}: no header row (only comments or blank lines)",
            path.display()
        ));
    };
    let header = split_csv_line(header_text)
        .into_iter()
        .map(|h| h.trim().to_string())
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    for (line, text) in lines.iter().skip(1) {
        let fields = split_csv_line(text);
        if fields.len() != header.len() {
            return Err(format!(
                "{role} {}: line {line} has {} fields, header has {}",
                path.display(),
                fields.len(),
                header.len()
            ));
        }
        rows.push(CsvRow {
            line: *line,
            fields,
        });
    }
    Ok(CsvTable {
        path: path.to_path_buf(),
        header,
        rows,
        comments,
    })
}

fn field(row: &CsvRow, index: usize) -> &str {
    row.fields[index].trim()
}

fn parse_field(
    row: &CsvRow,
    index: usize,
    name: &str,
    role: &str,
    path: &Path,
) -> Result<f64, String> {
    let text = field(row, index);
    text.parse::<f64>().map_err(|_| {
        format!(
            "{role} {}: line {}: `{name}` = {text:?} is not a number",
            path.display(),
            row.line
        )
    })
}

// ============================================================================
// HRTF data
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub freq_hz: f64,
    pub value_db: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    pub comparison: String,
    pub ear: String,
    pub points: Vec<Point>,
}

impl Series {
    pub fn label(&self) -> String {
        format!("{} {}", self.comparison, self.ear)
    }

    fn is_simulated(&self) -> bool {
        self.comparison.eq_ignore_ascii_case("simulated")
    }
}

#[derive(Clone, Debug)]
pub struct HrtfReport {
    pub source: PathBuf,
    pub series: Vec<Series>,
    /// Distinct `n` values seen per comparison, for the legend.
    pub n_by_comparison: BTreeMap<String, BTreeSet<u64>>,
    pub comments: Vec<String>,
}

impl HrtfReport {
    /// Distinct band frequencies across all series, ascending.
    pub fn bands_hz(&self) -> Vec<f64> {
        let mut f: Vec<f64> = self
            .series
            .iter()
            .flat_map(|s| s.points.iter().map(|p| p.freq_hz))
            .collect();
        f.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        f.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        f
    }

    fn n_text(&self, comparison: &str) -> Option<String> {
        let set = self.n_by_comparison.get(comparison)?;
        if set.len() == 1 {
            Some(format!("n={}", set.iter().next().unwrap()))
        } else {
            Some("n varies".to_string())
        }
    }
}

pub fn parse_hrtf_csv(path: &Path) -> Result<HrtfReport, String> {
    let role = "hrtf CSV";
    let table = read_csv(path, role)?;
    let i_cmp = table.column(role, "comparison")?;
    let i_ear = table.column(role, "ear")?;
    let i_band = table.column(role, "band_hz")?;
    let i_shape = table.column(role, "shape_rms_db")?;
    let i_n = table.optional_column("n");

    let mut series: Vec<Series> = Vec::new();
    let mut n_by_comparison: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    for row in &table.rows {
        let comparison = field(row, i_cmp).to_string();
        let ear = field(row, i_ear).to_string();
        if comparison.is_empty() || ear.is_empty() {
            return Err(format!(
                "{role} {}: line {}: empty `comparison` or `ear`",
                path.display(),
                row.line
            ));
        }
        let freq = parse_field(row, i_band, "band_hz", role, path)?;
        let value = parse_field(row, i_shape, "shape_rms_db", role, path)?;
        if !(freq.is_finite() && freq > 0.0) {
            return Err(format!(
                "{role} {}: line {}: `band_hz` must be positive, got {freq}",
                path.display(),
                row.line
            ));
        }
        if !(value.is_finite() && value >= 0.0) {
            return Err(format!(
                "{role} {}: line {}: `shape_rms_db` must be finite and non-negative, got {value}",
                path.display(),
                row.line
            ));
        }
        if let Some(ix) = i_n
            && let Ok(n) = field(row, ix).parse::<u64>()
        {
            n_by_comparison
                .entry(comparison.clone())
                .or_default()
                .insert(n);
        }
        match series
            .iter_mut()
            .find(|s| s.comparison == comparison && s.ear == ear)
        {
            Some(s) => s.points.push(Point {
                freq_hz: freq,
                value_db: value,
            }),
            None => series.push(Series {
                comparison: comparison.clone(),
                ear,
                points: vec![Point {
                    freq_hz: freq,
                    value_db: value,
                }],
            }),
        }
    }

    if series.is_empty() {
        return Err(format!("{role} {}: no data rows", path.display()));
    }
    for s in &mut series {
        s.points.sort_by(|a, b| {
            a.freq_hz
                .partial_cmp(&b.freq_hz)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if s.points.len() < 2 {
            return Err(format!(
                "{role} {}: series `{}` has {} point(s); a line needs at least 2",
                path.display(),
                s.label(),
                s.points.len()
            ));
        }
    }
    let report = HrtfReport {
        source: path.to_path_buf(),
        series,
        n_by_comparison,
        comments: table.comments,
    };
    if report.bands_hz().len() < 2 {
        return Err(format!(
            "{role} {}: fewer than two distinct `band_hz` values; a by-band chart needs a \
             frequency axis",
            path.display()
        ));
    }
    Ok(report)
}

// ============================================================================
// Room data
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct RoomPoint {
    pub room: String,
    pub band_hz: f64,
    pub t30_s: f64,
    pub reference_s: f64,
    pub delta_pct: f64,
}

impl RoomPoint {
    /// Outside the ±5 % band the harness grades against.
    pub fn is_outlier(&self) -> bool {
        self.delta_pct.abs() > 5.0
    }
}

#[derive(Clone, Debug)]
pub struct RoomReport {
    pub source: PathBuf,
    pub band_hz: f64,
    pub points: Vec<RoomPoint>,
}

pub fn parse_room_csv(path: &Path) -> Result<RoomReport, String> {
    let role = "room CSV";
    let table = read_csv(path, role)?;
    let i_room = table.column(role, "room")?;
    let i_band = table.column(role, "band_hz")?;
    let i_t30 = table.column(role, "t30_s")?;
    let i_ref = table.column(role, "reference_s")?;
    let i_delta = table.column(role, "delta_pct")?;

    let mut points = Vec::new();
    for row in &table.rows {
        // Bands the dataset does not publish a reference for are the measured
        // profile, not comparison points; only referenced rows are plotted.
        if field(row, i_ref).is_empty() {
            continue;
        }
        let room = field(row, i_room).to_string();
        if room.is_empty() {
            return Err(format!(
                "{role} {}: line {}: empty `room` on a referenced row",
                path.display(),
                row.line
            ));
        }
        let band = parse_field(row, i_band, "band_hz", role, path)?;
        let t30 = parse_field(row, i_t30, "t30_s", role, path)?;
        let reference = parse_field(row, i_ref, "reference_s", role, path)?;
        let delta = parse_field(row, i_delta, "delta_pct", role, path)?;
        if !(reference.is_finite() && reference > 0.0) {
            return Err(format!(
                "{role} {}: line {}: `reference_s` must be positive, got {reference}",
                path.display(),
                row.line
            ));
        }
        if !(t30.is_finite() && t30 > 0.0) {
            return Err(format!(
                "{role} {}: line {}: `t30_s` must be positive, got {t30}",
                path.display(),
                row.line
            ));
        }
        if !delta.is_finite() {
            return Err(format!(
                "{role} {}: line {}: `delta_pct` is not finite",
                path.display(),
                row.line
            ));
        }
        points.push(RoomPoint {
            room,
            band_hz: band,
            t30_s: t30,
            reference_s: reference,
            delta_pct: delta,
        });
    }

    if points.is_empty() {
        return Err(format!(
            "{role} {}: no rows carry a `reference_s` value; nothing to plot",
            path.display()
        ));
    }
    let band = points[0].band_hz;
    if points.iter().any(|p| (p.band_hz - band).abs() > 1e-9) {
        let bands: Vec<String> = {
            let mut set = BTreeSet::new();
            for p in &points {
                set.insert(format!("{}", p.band_hz));
            }
            set.into_iter().collect()
        };
        return Err(format!(
            "{role} {}: referenced rows span several bands ({}); one scatter needs one band",
            path.display(),
            bands.join(", ")
        ));
    }
    Ok(RoomReport {
        source: path.to_path_buf(),
        band_hz: band,
        points,
    })
}

// ============================================================================
// Axes
// ============================================================================

/// Plot geometry plus the data ranges the mappings use.
#[derive(Clone, Copy, Debug)]
pub struct PlotAxes {
    pub x0: f64,
    pub y0: f64,
    pub width: f64,
    pub height: f64,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    /// Logarithmic x (the by-band HRTF chart). Linear otherwise.
    pub log_x: bool,
    pub y_step: f64,
}

impl PlotAxes {
    pub fn x_of(&self, value: f64) -> f64 {
        let t = if self.log_x {
            (value / self.x_min).ln() / (self.x_max / self.x_min).ln()
        } else {
            (value - self.x_min) / (self.x_max - self.x_min)
        };
        self.x0 + self.width * t
    }

    pub fn y_of(&self, value: f64) -> f64 {
        self.y0 + self.height * (self.y_max - value) / (self.y_max - self.y_min)
    }
}

/// A 1-2-5 step that yields roughly `target` ticks over `raw`.
fn nice_step(raw: f64) -> f64 {
    if !(raw.is_finite() && raw > 0.0) {
        return 1.0;
    }
    let mag = 10f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let m = if norm <= 1.5 {
        1.0
    } else if norm <= 3.0 {
        2.0
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    m * mag
}

/// Y bounds anchored at zero, plus the tick step, for a non-negative quantity.
fn zero_based_bounds(max: f64) -> (f64, f64, f64) {
    let max = if max.is_finite() && max > 0.0 {
        max
    } else {
        1.0
    };
    let step = nice_step(max / 6.0);
    let hi = (max / step).ceil() * step;
    (0.0, hi.max(step), step)
}

fn tick_values(lo: f64, hi: f64, step: f64) -> Vec<f64> {
    let mut out = Vec::new();
    let n = ((hi - lo) / step).round() as usize;
    for i in 0..=n.min(200) {
        out.push(lo + i as f64 * step);
    }
    out
}

pub fn hrtf_axes(report: &HrtfReport) -> PlotAxes {
    let bands = report.bands_hz();
    let x_min = bands[0];
    let x_max = *bands.last().unwrap();
    let max_value = report
        .series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.value_db))
        .fold(0.0_f64, f64::max);
    let (y_min, y_max, y_step) = zero_based_bounds(max_value);
    PlotAxes {
        x0: 84.0,
        y0: 72.0,
        width: 828.0,
        height: 400.0,
        x_min,
        x_max,
        y_min,
        y_max,
        log_x: true,
        y_step,
    }
}

pub fn room_axes(report: &RoomReport) -> PlotAxes {
    let max_value = report
        .points
        .iter()
        .fold(0.0_f64, |m, p| m.max(p.reference_s).max(p.t30_s));
    let (y_min, y_max, y_step) = zero_based_bounds(max_value);
    PlotAxes {
        x0: 84.0,
        y0: 92.0,
        width: 520.0,
        height: 520.0,
        x_min: 0.0,
        x_max: y_max,
        y_min,
        y_max,
        log_x: false,
        y_step,
    }
}

/// Constrain a through-origin line `y = slope * x` to the plot rectangle and
/// return its data-space end point.
fn through_origin_end(axes: &PlotAxes, slope: f64) -> (f64, f64) {
    let x_end = if slope * axes.x_max <= axes.y_max {
        axes.x_max
    } else {
        axes.y_max / slope
    };
    (x_end, slope * x_end)
}

// ============================================================================
// SVG helpers
// ============================================================================

fn f2(v: f64) -> String {
    let s = format!("{v:.2}");
    if s == "-0.00" { "0.00".to_string() } else { s }
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// The input file's name: the only source identifier a figure embeds, so the
/// output does not depend on the path the CSV was read from.
fn source_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string())
}

/// Harness comment lines become part of the SVG description. Replace a token
/// that looks like an absolute path with its file name, so no machine-specific
/// path leaks into the figure.
fn sanitize_comment_line(line: &str) -> String {
    line.split(' ')
        .map(|token| {
            if !token.starts_with('/') {
                return token.to_string();
            }
            let cut = token.find([':', ',', ';']).unwrap_or(token.len());
            let (body, suffix) = token.split_at(cut);
            let name = Path::new(body)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| body.to_string());
            format!("{name}{suffix}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn freq_label(hz: f64) -> String {
    if hz >= 1000.0 {
        let k = hz / 1000.0;
        if (k.fract()).abs() < 1e-9 {
            format!("{k:.0}k")
        } else {
            format!("{k:.1}k")
        }
    } else if (hz.fract()).abs() < 1e-9 {
        format!("{hz:.0}")
    } else {
        format!("{hz:.1}")
    }
}

fn svg_open(width: u32, height: u32, title: &str, desc: &str) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" \
         viewBox=\"0 0 {width} {height}\" role=\"img\" aria-labelledby=\"fig-title fig-desc\">"
    );
    let _ = writeln!(s, "<title id=\"fig-title\">{}</title>", esc(title));
    let _ = writeln!(s, "<desc id=\"fig-desc\">{}</desc>", esc(desc));
    let _ = writeln!(
        s,
        "<rect width=\"{width}\" height=\"{height}\" fill=\"#ffffff\"/>"
    );
    s
}

// An SVG text element carries exactly these attributes; bundling them into a
// struct would obscure the call sites without removing the arguments.
#[allow(clippy::too_many_arguments)]
fn text(
    out: &mut String,
    x: f64,
    y: f64,
    size: f64,
    anchor: &str,
    weight: &str,
    fill: &str,
    body: &str,
) {
    let _ = writeln!(
        out,
        "<text x=\"{}\" y=\"{}\" font-family=\"sans-serif\" font-size=\"{}\" \
         text-anchor=\"{anchor}\" font-weight=\"{weight}\" fill=\"{fill}\">{}</text>",
        f2(x),
        f2(y),
        f2(size),
        esc(body)
    );
}

fn grid_line(out: &mut String, x1: f64, y1: f64, x2: f64, y2: f64) {
    let _ = writeln!(
        out,
        "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#e5e7eb\" \
         stroke-width=\"1\"/>",
        f2(x1),
        f2(y1),
        f2(x2),
        f2(y2)
    );
}

// ============================================================================
// HRTF figure: BEM vs HUTUBS
// ============================================================================

fn series_color(series: &Series, index: usize) -> &'static str {
    match series.ear.to_ascii_lowercase().as_str() {
        "left" => "#1f4e9c",
        "right" => "#b03a2e",
        _ => ["#1f4e9c", "#b03a2e", "#2e7d32", "#6a1b9a"][index % 4],
    }
}

fn series_dash(series: &Series) -> Option<&'static str> {
    if series.is_simulated() {
        Some("6 4")
    } else {
        None
    }
}

pub fn map_series(series: &Series, axes: &PlotAxes) -> Vec<(f64, f64)> {
    series
        .points
        .iter()
        .map(|p| (axes.x_of(p.freq_hz), axes.y_of(p.value_db)))
        .collect()
}

pub fn render_hrtf_svg(report: &HrtfReport) -> String {
    const W: u32 = 960;
    const H: u32 = 560;
    let axes = hrtf_axes(report);
    let title = "BEM vs HUTUBS (pp1): per-band shape RMS, measured vs simulated";
    let desc = format!(
        "{} Source: {} · fields: {}{}.",
        report
            .comments
            .iter()
            .map(|line| sanitize_comment_line(line))
            .collect::<Vec<_>>()
            .join(" | "),
        source_name(&report.source),
        HRTF_FIELDS.join(", "),
        if report.n_by_comparison.is_empty() {
            String::new()
        } else {
            ", n".to_string()
        }
    );
    let mut s = svg_open(W, H, title, &desc);

    text(
        &mut s, 480.0, 30.0, 17.0, "middle", "bold", "#111111", title,
    );
    text(
        &mut s,
        480.0,
        50.0,
        11.0,
        "middle",
        "normal",
        "#555555",
        "FMM-BEM HRTF against the measured and Mesh2HRTF-simulated HUTUBS pp1 sets; lower is closer.",
    );

    // Plot frame.
    let left = axes.x0;
    let right = axes.x0 + axes.width;
    let top = axes.y0;
    let bottom = axes.y0 + axes.height;
    let _ = writeln!(
        s,
        "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#fcfcfd\" \
         stroke=\"#9ca3af\" stroke-width=\"1\"/>",
        f2(left),
        f2(top),
        f2(axes.width),
        f2(axes.height)
    );

    // Y grid and labels.
    for v in tick_values(axes.y_min, axes.y_max, axes.y_step) {
        let y = axes.y_of(v);
        grid_line(&mut s, left, y, right, y);
        text(
            &mut s,
            left - 10.0,
            y + 4.0,
            11.0,
            "end",
            "normal",
            "#374151",
            &format!("{v:.0}"),
        );
    }
    let y_title_y = top + axes.height / 2.0;
    let _ = writeln!(
        s,
        "<text x=\"16\" y=\"{}\" font-family=\"sans-serif\" font-size=\"12\" \
         text-anchor=\"middle\" fill=\"#111111\" \
         transform=\"rotate(-90 16 {})\">shape RMS (dB)</text>",
        f2(y_title_y),
        f2(y_title_y)
    );

    // X ticks at the measured band centres.
    for &f in &report.bands_hz() {
        let x = axes.x_of(f);
        let _ = writeln!(
            s,
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#e5e7eb\" \
             stroke-width=\"1\"/>",
            f2(x),
            f2(bottom),
            f2(x),
            f2(bottom + 6.0)
        );
        text(
            &mut s,
            x,
            bottom + 22.0,
            11.0,
            "middle",
            "normal",
            "#374151",
            &freq_label(f),
        );
    }
    text(
        &mut s,
        left + axes.width / 2.0,
        bottom + 44.0,
        12.0,
        "middle",
        "normal",
        "#111111",
        "band centre frequency (Hz, logarithmic)",
    );

    // Series.
    for (index, series) in report.series.iter().enumerate() {
        let color = series_color(series, index);
        let pts = map_series(series, &axes);
        let points = pts
            .iter()
            .map(|(x, y)| format!("{},{}", f2(*x), f2(*y)))
            .collect::<Vec<_>>()
            .join(" ");
        let dash = match series_dash(series) {
            Some(d) => format!(" stroke-dasharray=\"{d}\""),
            None => String::new(),
        };
        let _ = writeln!(
            s,
            "<polyline class=\"series\" data-comparison=\"{}\" data-ear=\"{}\" fill=\"none\" \
             stroke=\"{color}\" stroke-width=\"2\" stroke-linejoin=\"round\"{dash} \
             points=\"{points}\"/>",
            esc(&series.comparison),
            esc(&series.ear)
        );
        for (x, y) in pts {
            let _ = writeln!(
                s,
                "<circle class=\"pt\" data-comparison=\"{}\" data-ear=\"{}\" cx=\"{}\" \
                 cy=\"{}\" r=\"2.8\" fill=\"{color}\"/>",
                esc(&series.comparison),
                esc(&series.ear),
                f2(x),
                f2(y)
            );
        }
    }

    // Legend, inside the empty top-left of the plot.
    let legend_x = left + 22.0;
    let legend_y = top + 18.0;
    let rows = report.series.len() as f64;
    let _ = writeln!(
        s,
        "<rect x=\"{}\" y=\"{}\" width=\"330\" height=\"{}\" fill=\"#ffffff\" \
         fill-opacity=\"0.92\" stroke=\"#d1d5db\" stroke-width=\"1\"/>",
        f2(legend_x - 6.0),
        f2(legend_y - 14.0),
        f2(rows * 20.0 + 14.0)
    );
    for (index, series) in report.series.iter().enumerate() {
        let y = legend_y + index as f64 * 20.0;
        let color = series_color(series, index);
        let dash = match series_dash(series) {
            Some(d) => format!(" stroke-dasharray=\"{d}\""),
            None => String::new(),
        };
        let _ = writeln!(
            s,
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"{color}\" \
             stroke-width=\"2\"{dash}/>",
            f2(legend_x),
            f2(y),
            f2(legend_x + 26.0),
            f2(y)
        );
        let n = report
            .n_text(&series.comparison)
            .map(|n| format!(" ({n})"))
            .unwrap_or_default();
        text(
            &mut s,
            legend_x + 34.0,
            y + 4.0,
            11.0,
            "start",
            "normal",
            "#111111",
            &format!("{}{n}", series.label()),
        );
    }

    // Footer: source, fields, units.
    let n_note = {
        let mut parts = Vec::new();
        for comparison in report.n_by_comparison.keys() {
            if let Some(t) = report.n_text(comparison) {
                parts.push(format!("{comparison} {t}"));
            }
        }
        if parts.is_empty() {
            String::new()
        } else {
            format!(" · directions: {}", parts.join(", "))
        }
    };
    let file = source_name(&report.source);
    text(
        &mut s,
        24.0,
        528.0,
        10.0,
        "start",
        "normal",
        "#6b7280",
        &format!(
            "source: {file} · fields: {}{} · x: band centre (Hz, log) · y: shape RMS (dB)",
            HRTF_FIELDS.join(", "),
            if report.n_by_comparison.is_empty() {
                ""
            } else {
                ", n"
            }
        ),
    );
    if !n_note.is_empty() {
        text(
            &mut s,
            24.0,
            544.0,
            10.0,
            "start",
            "normal",
            "#6b7280",
            &format!("HUTUBS pp1{n_note}"),
        );
    }

    s.push_str("</svg>\n");
    s
}

// ============================================================================
// Room figure: OpenAIR
// ============================================================================

pub fn map_room_points(report: &RoomReport, axes: &PlotAxes) -> Vec<(f64, f64)> {
    report
        .points
        .iter()
        .map(|p| (axes.x_of(p.reference_s), axes.y_of(p.t30_s)))
        .collect()
}

pub fn render_room_svg(report: &RoomReport) -> String {
    const W: u32 = 960;
    const H: u32 = 730;
    let axes = room_axes(report);
    let title = "OpenAIR room T30 at 500 Hz: estimate vs reference";
    let desc = format!(
        "OpenAIR RIRs, {} rooms at {} Hz. Dashed lines are the ±5 % band. Source: {} · fields: {}.",
        report.points.len(),
        report.band_hz,
        source_name(&report.source),
        ROOM_FIELDS.join(", ")
    );
    let mut s = svg_open(W, H, title, &desc);

    text(
        &mut s, 480.0, 30.0, 17.0, "middle", "bold", "#111111", title,
    );
    let outliers = report.points.iter().filter(|p| p.is_outlier()).count();
    text(
        &mut s,
        480.0,
        50.0,
        11.0,
        "middle",
        "normal",
        "#555555",
        &format!(
            "{} rooms · {} within ±5 % · {} outside (red ring); dashed lines mark the ±5 % band.",
            report.points.len(),
            report.points.len() - outliers,
            outliers
        ),
    );

    let left = axes.x0;
    let right = axes.x0 + axes.width;
    let top = axes.y0;
    let bottom = axes.y0 + axes.height;
    let _ = writeln!(
        s,
        "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"#fcfcfd\" \
         stroke=\"#9ca3af\" stroke-width=\"1\"/>",
        f2(left),
        f2(top),
        f2(axes.width),
        f2(axes.height)
    );

    for v in tick_values(axes.y_min, axes.y_max, axes.y_step) {
        let y = axes.y_of(v);
        grid_line(&mut s, left, y, right, y);
        text(
            &mut s,
            left - 10.0,
            y + 4.0,
            11.0,
            "end",
            "normal",
            "#374151",
            &format!("{v:.0}"),
        );
        let x = axes.x_of(v);
        let _ = writeln!(
            s,
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#e5e7eb\" \
             stroke-width=\"1\"/>",
            f2(x),
            f2(top),
            f2(x),
            f2(bottom)
        );
        text(
            &mut s,
            x,
            bottom + 20.0,
            11.0,
            "middle",
            "normal",
            "#374151",
            &format!("{v:.0}"),
        );
    }
    let _ = writeln!(
        s,
        "<text x=\"24\" y=\"{}\" font-family=\"sans-serif\" font-size=\"12\" \
         text-anchor=\"middle\" fill=\"#111111\" \
         transform=\"rotate(-90 24 {})\">estimated T30 (s)</text>",
        f2(top + axes.height / 2.0),
        f2(top + axes.height / 2.0)
    );
    text(
        &mut s,
        left + axes.width / 2.0,
        bottom + 44.0,
        12.0,
        "middle",
        "normal",
        "#111111",
        "reference T30 (s)",
    );

    // Identity and ±5 % band lines, clipped to the plot rectangle.
    let (ix, iy) = through_origin_end(&axes, 1.0);
    let _ = writeln!(
        s,
        "<line class=\"identity\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#bdc3c7\" \
         stroke-width=\"1\" stroke-dasharray=\"2 4\"/>",
        f2(axes.x_of(0.0)),
        f2(axes.y_of(0.0)),
        f2(axes.x_of(ix)),
        f2(axes.y_of(iy))
    );
    for slope in [0.95_f64, 1.05_f64] {
        let (ex, ey) = through_origin_end(&axes, slope);
        let _ = writeln!(
            s,
            "<line class=\"band\" x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#7f8c8d\" \
             stroke-width=\"1\" stroke-dasharray=\"5 4\"/>",
            f2(axes.x_of(0.0)),
            f2(axes.y_of(0.0)),
            f2(axes.x_of(ex)),
            f2(axes.y_of(ey))
        );
    }
    text(
        &mut s,
        axes.x_of(axes.x_max * 0.82),
        axes.y_of(axes.x_max * 0.82 * 1.05) - 8.0,
        10.0,
        "start",
        "normal",
        "#5d6d7e",
        "±5 %",
    );

    // Points.
    let mapped = map_room_points(report, &axes);
    for (index, (point, (x, y))) in report.points.iter().zip(mapped.iter()).enumerate() {
        let outlier = point.is_outlier();
        let fill = if outlier { "#c0392b" } else { "#1f4e9c" };
        if outlier {
            let _ = writeln!(
                s,
                "<circle class=\"outlier\" data-room=\"{}\" cx=\"{}\" cy=\"{}\" r=\"9\" \
                 fill=\"none\" stroke=\"#c0392b\" stroke-width=\"2\"/>",
                esc(&point.room),
                f2(*x),
                f2(*y)
            );
        }
        let _ = writeln!(
            s,
            "<circle class=\"pt\" data-room=\"{}\" cx=\"{}\" cy=\"{}\" r=\"5\" \
             fill=\"{fill}\"/>",
            esc(&point.room),
            f2(*x),
            f2(*y)
        );
        text(
            &mut s,
            *x,
            *y + 2.6,
            7.5,
            "middle",
            "bold",
            "#ffffff",
            &format!("{}", index + 1),
        );
    }

    // Legend: number, full CSV room name, reference/estimate/delta.
    let legend_x = 636.0;
    let legend_y = 100.0;
    text(
        &mut s,
        legend_x,
        legend_y - 18.0,
        12.0,
        "start",
        "bold",
        "#111111",
        "rooms (CSV order)",
    );
    for (index, point) in report.points.iter().enumerate() {
        let y = legend_y + index as f64 * 52.0;
        let color = if point.is_outlier() {
            "#c0392b"
        } else {
            "#111111"
        };
        let name_font = if point.room.chars().count() > 46 {
            9.5
        } else {
            10.5
        };
        text(
            &mut s,
            legend_x,
            y,
            name_font,
            "start",
            "normal",
            color,
            &format!("{}. {}", index + 1, point.room),
        );
        text(
            &mut s,
            legend_x + 12.0,
            y + 14.0,
            9.0,
            "start",
            "normal",
            "#555555",
            &format!(
                "ref {:.2} s · est {:.2} s · Δ {:+.2} %{}",
                point.reference_s,
                point.t30_s,
                point.delta_pct,
                if point.is_outlier() {
                    " (outside ±5 %)"
                } else {
                    ""
                }
            ),
        );
    }

    let file = source_name(&report.source);
    text(
        &mut s,
        24.0,
        690.0,
        10.0,
        "start",
        "normal",
        "#6b7280",
        &format!(
            "source: {file} · fields: {} · band: {} Hz · band lines: ±5 % of the reference",
            ROOM_FIELDS.join(", "),
            report.band_hz
        ),
    );
    text(
        &mut s,
        24.0,
        706.0,
        10.0,
        "start",
        "normal",
        "#6b7280",
        "estimate = t30_s (ISO 3382-1 octave T30) · reference = reference_s (OpenAIR published RT60)",
    );

    s.push_str("</svg>\n");
    s
}

// ============================================================================
// CLI
// ============================================================================

#[derive(Debug)]
struct Args {
    hrtf: PathBuf,
    room: PathBuf,
    out_dir: PathBuf,
    help: bool,
}

fn default_args() -> Args {
    Args {
        hrtf: PathBuf::new(),
        room: PathBuf::new(),
        out_dir: PathBuf::from(DEFAULT_OUT_DIR),
        help: false,
    }
}

const USAGE: &str = "\
figures — deterministic SVG figures from the validation CSVs

usage: figures --hrtf PATH --room PATH [--out-dir DIR] [--help]

  --hrtf PATH     hrtf_results.csv from the HRTF harness (required)
  --room PATH     room_t30.csv from the room harness (required)
  --out-dir DIR   output directory (default: docs/figures)

No input path is compiled in. Writes bem_vs_hutubs.svg and room_vs_openair.svg,
then prints each path and byte size.";

fn parse_args(argv: impl IntoIterator<Item = String>) -> Result<Args, String> {
    let mut args = default_args();
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--help" | "-h" => args.help = true,
            "--hrtf" => {
                args.hrtf =
                    PathBuf::from(it.next().ok_or_else(|| "--hrtf needs a path".to_string())?)
            }
            "--room" => {
                args.room =
                    PathBuf::from(it.next().ok_or_else(|| "--room needs a path".to_string())?)
            }
            "--out-dir" => {
                args.out_dir = PathBuf::from(
                    it.next()
                        .ok_or_else(|| "--out-dir needs a path".to_string())?,
                )
            }
            other => return Err(format!("unknown argument `{other}` (try --help)")),
        }
    }
    if !args.help {
        if args.hrtf.as_os_str().is_empty() {
            return Err(format!(
                "--hrtf is required: path to the harness output {HRTF_CSV_NAME}; \
                 no default path is compiled in"
            ));
        }
        if args.room.as_os_str().is_empty() {
            return Err(format!(
                "--room is required: path to the harness output {ROOM_CSV_NAME}; \
                 no default path is compiled in"
            ));
        }
    }
    Ok(args)
}

fn write_svg(path: &Path, svg: &str) -> Result<usize, String> {
    std::fs::write(path, svg).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    Ok(svg.len())
}

fn run(argv: impl IntoIterator<Item = String>) -> Result<(), String> {
    let args = parse_args(argv)?;
    if args.help {
        println!("{USAGE}");
        return Ok(());
    }
    let hrtf = parse_hrtf_csv(&args.hrtf)?;
    let room = parse_room_csv(&args.room)?;

    println!(
        "hrtf: {} series × {} bands from {} (fields: {}{})",
        hrtf.series.len(),
        hrtf.bands_hz().len(),
        args.hrtf.display(),
        HRTF_FIELDS.join(", "),
        if hrtf.n_by_comparison.is_empty() {
            ""
        } else {
            ", n"
        }
    );
    println!(
        "room: {} rooms at {} Hz from {} (fields: {})",
        room.points.len(),
        room.band_hz,
        args.room.display(),
        ROOM_FIELDS.join(", ")
    );

    std::fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("cannot create {}: {e}", args.out_dir.display()))?;
    let hrtf_path = args.out_dir.join(HRTF_SVG_NAME);
    let room_path = args.out_dir.join(ROOM_SVG_NAME);
    let hrtf_bytes = write_svg(&hrtf_path, &render_hrtf_svg(&hrtf))?;
    let room_bytes = write_svg(&room_path, &render_room_svg(&room))?;
    println!("wrote {} ({hrtf_bytes} bytes)", hrtf_path.display());
    println!("wrote {} ({room_bytes} bytes)", room_path.display());
    Ok(())
}

fn main() {
    if let Err(e) = run(std::env::args().skip(1)) {
        eprintln!("figures: {e}");
        std::process::exit(1);
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Root of the private validation cache, supplied by the test runner.
    /// Expected layout: `<root>/results/{hrtf_results.csv,room_t30.csv}`.
    const VALIDATION_ROOT_ENV: &str = "ABRAS_VALIDATION_ROOT";

    fn validation_root() -> Option<PathBuf> {
        match std::env::var_os(VALIDATION_ROOT_ENV) {
            Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
            _ => None,
        }
    }

    /// Ends the calling test with a skip line when the private validation cache
    /// is not configured, the same way the pipeline tests skip their sample.
    macro_rules! require_validation {
        ($path:expr) => {
            match $path {
                Some(path) => path,
                None => {
                    eprintln!(
                        "skipping: {VALIDATION_ROOT_ENV} is not set; this test needs the \
                         validation cache (results/{HRTF_CSV_NAME} and results/{ROOM_CSV_NAME})"
                    );
                    return;
                }
            }
        };
    }

    fn hrtf_path() -> Option<PathBuf> {
        let p = validation_root()?.join("results").join(HRTF_CSV_NAME);
        assert!(
            p.exists(),
            "validation HRTF CSV missing at {} — run the validation harness first",
            p.display()
        );
        Some(p)
    }

    fn room_path() -> Option<PathBuf> {
        let p = validation_root()?.join("results").join(ROOM_CSV_NAME);
        assert!(
            p.exists(),
            "validation room CSV missing at {} — run the validation harness first",
            p.display()
        );
        Some(p)
    }

    fn temp_csv(name: &str, body: &str) -> PathBuf {
        let path =
            std::env::temp_dir().join(format!("abras_figures_{}_{}.csv", std::process::id(), name));
        std::fs::write(&path, body).expect("write temp CSV");
        path
    }

    fn series<'a>(report: &'a HrtfReport, comparison: &str, ear: &str) -> &'a Series {
        report
            .series
            .iter()
            .find(|s| s.comparison == comparison && s.ear == ear)
            .unwrap_or_else(|| panic!("no series {comparison}/{ear}"))
    }

    fn svg_series_points(svg: &str, comparison: &str, ear: &str) -> Vec<(f64, f64)> {
        let needle =
            format!("class=\"series\" data-comparison=\"{comparison}\" data-ear=\"{ear}\"");
        let start = svg
            .find(&needle)
            .unwrap_or_else(|| panic!("no polyline for {comparison}/{ear}"));
        let tail = &svg[start..];
        let p = tail.find("points=\"").expect("points attribute") + "points=\"".len();
        let q = p + tail[p..].find('"').expect("closing quote");
        tail[p..q]
            .split_whitespace()
            .map(|pair| {
                let (x, y) = pair.split_once(',').expect("x,y pair");
                (
                    x.parse::<f64>().expect("x number"),
                    y.parse::<f64>().expect("y number"),
                )
            })
            .collect()
    }

    fn count_class(svg: &str, class: &str) -> usize {
        svg.matches(&format!("class=\"{class}\"")).count()
    }

    /// The description embeds harness comments and the source CSV; neither may
    /// carry a machine-specific absolute path.
    fn assert_desc_has_no_absolute_paths(svg: &str) {
        let start = svg.find("<desc").expect("desc element");
        let end = start + svg[start..].find("</desc>").expect("desc close");
        let desc = &svg[start..end];
        for token in desc.split_whitespace() {
            let token = token.trim_matches(|c: char| {
                matches!(c, ',' | ';' | ':' | '.' | '(' | ')' | '"' | '\'')
            });
            assert!(
                !token.starts_with('/'),
                "absolute path token {token:?} in desc: {desc}"
            );
        }
        assert!(
            !desc.contains("Source: /"),
            "source must be cited by file name only: {desc}"
        );
    }

    #[test]
    fn real_hrtf_csv_parses_four_series_of_eight_bands() {
        let report =
            parse_hrtf_csv(&require_validation!(hrtf_path())).expect("real HRTF CSV parses");
        assert_eq!(report.series.len(), 4, "measured/simulated × left/right");
        let expected = [
            125.0, 250.0, 500.0, 1_000.0, 2_000.0, 4_000.0, 8_000.0, 16_000.0,
        ];
        for s in &report.series {
            assert_eq!(s.points.len(), 8, "{} must have 8 bands", s.label());
            let freqs: Vec<f64> = s.points.iter().map(|p| p.freq_hz).collect();
            assert_eq!(freqs, expected, "{} band frequencies", s.label());
        }
        let measured_left = series(&report, "measured", "left");
        let min = measured_left
            .points
            .iter()
            .map(|p| p.value_db)
            .fold(f64::INFINITY, f64::min);
        let max = measured_left
            .points
            .iter()
            .map(|p| p.value_db)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((min - 0.1272).abs() < 1e-9, "min {min}");
        assert!((max - 10.2120).abs() < 1e-9, "max {max}");
        assert_eq!(measured_left.points[0].freq_hz, 125.0);
        assert_eq!(measured_left.points[0].value_db, 0.1272);
        assert_eq!(measured_left.points[7].value_db, 10.2120);
    }

    #[test]
    fn real_room_csv_has_eight_referenced_rooms_at_500_hz() {
        let report =
            parse_room_csv(&require_validation!(room_path())).expect("real room CSV parses");
        assert_eq!(
            report.points.len(),
            8,
            "8/8 OpenAIR RIRs carry a 500 Hz reference"
        );
        assert_eq!(report.band_hz, 500.0);
        let ref_min = report
            .points
            .iter()
            .map(|p| p.reference_s)
            .fold(f64::INFINITY, f64::min);
        let ref_max = report
            .points
            .iter()
            .map(|p| p.reference_s)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((ref_min - 0.21).abs() < 1e-9, "reference min {ref_min}");
        assert!((ref_max - 12.45).abs() < 1e-9, "reference max {ref_max}");
        let est_min = report
            .points
            .iter()
            .map(|p| p.t30_s)
            .fold(f64::INFINITY, f64::min);
        let est_max = report
            .points
            .iter()
            .map(|p| p.t30_s)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((est_min - 0.205310).abs() < 1e-9, "estimate min {est_min}");
        assert!((est_max - 12.144219).abs() < 1e-9, "estimate max {est_max}");

        let outliers: Vec<&str> = report
            .points
            .iter()
            .filter(|p| p.is_outlier())
            .map(|p| p.room.as_str())
            .collect();
        assert_eq!(
            outliers,
            vec!["1st_baptist_nashville", "york_minster"],
            "the two rooms outside ±5 %"
        );
    }

    #[test]
    fn room_delta_pct_matches_the_sides_it_reports() {
        let report =
            parse_room_csv(&require_validation!(room_path())).expect("real room CSV parses");
        for p in &report.points {
            let computed = (p.t30_s - p.reference_s) / p.reference_s * 100.0;
            assert!(
                (computed - p.delta_pct).abs() < 0.01,
                "{}: delta_pct {} vs computed {computed}",
                p.room,
                p.delta_pct
            );
        }
    }

    #[test]
    fn hrtf_svg_has_four_polylines_of_eight_points() {
        let report =
            parse_hrtf_csv(&require_validation!(hrtf_path())).expect("real HRTF CSV parses");
        let svg = render_hrtf_svg(&report);
        assert_eq!(count_class(&svg, "series"), 4, "one polyline per series");
        assert_eq!(count_class(&svg, "pt"), 32, "4 series × 8 points");
        for s in &report.series {
            let pts = svg_series_points(&svg, &s.comparison, &s.ear);
            assert_eq!(pts.len(), 8, "{} polyline points", s.label());
        }
        assert!(svg.starts_with("<svg "), "an SVG document");
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("shape RMS (dB)"), "y axis unit");
        assert!(svg.contains("logarithmic"), "x axis scale");
        assert!(svg.contains("hrtf_results.csv"), "source CSV named");
        assert!(svg.contains("shape_rms_db"), "source field named");
        assert_desc_has_no_absolute_paths(&svg);
    }

    #[test]
    fn hrtf_svg_points_follow_the_axis_mapping() {
        let report =
            parse_hrtf_csv(&require_validation!(hrtf_path())).expect("real HRTF CSV parses");
        let axes = hrtf_axes(&report);
        let svg = render_hrtf_svg(&report);
        for s in &report.series {
            let expected = map_series(s, &axes);
            let actual = svg_series_points(&svg, &s.comparison, &s.ear);
            for (i, ((ex, ey), (ax, ay))) in expected.iter().zip(actual.iter()).enumerate() {
                assert!(
                    (ex - ax).abs() < 0.01 && (ey - ay).abs() < 0.01,
                    "{} point {i}: svg ({ax},{ay}) vs axis ({ex},{ey})",
                    s.label()
                );
            }
        }
        // The extremes of the measured-left series are the CSV's min/max values,
        // and they must land where the axis says they do.
        let s = series(&report, "measured", "left");
        let max_point = s
            .points
            .iter()
            .max_by(|a, b| a.value_db.partial_cmp(&b.value_db).unwrap())
            .unwrap();
        assert!((axes.x_of(max_point.freq_hz) - (axes.x0 + axes.width)).abs() < 1e-9);
        assert!((axes.y_of(max_point.value_db) - axes.y_of(10.2120)).abs() < 1e-9);
    }

    #[test]
    fn one_kilohertz_sits_at_the_log_fraction_not_the_linear_one() {
        let report =
            parse_hrtf_csv(&require_validation!(hrtf_path())).expect("real HRTF CSV parses");
        let axes = hrtf_axes(&report);
        let log_fraction = (1_000.0_f64 / 125.0).ln() / (16_000.0_f64 / 125.0).ln();
        let got = (axes.x_of(1_000.0) - axes.x0) / axes.width;
        assert!(
            (got - log_fraction).abs() < 1e-9,
            "1 kHz at {got:.6} of the axis; the log fraction is {log_fraction:.6}"
        );
        let linear_fraction = (1_000.0 - 125.0) / (16_000.0 - 125.0);
        assert!(
            (got - linear_fraction).abs() > 0.1,
            "log and linear mappings must be distinguishable"
        );
        assert!(
            (axes.x_of(125.0) - axes.x0).abs() < 1e-9,
            "125 Hz at the left edge"
        );
        assert!(
            (axes.x_of(16_000.0) - (axes.x0 + axes.width)).abs() < 1e-9,
            "16 kHz at the right edge"
        );
        let mid_px = axes.width * log_fraction;
        let lin_px = axes.width * linear_fraction;
        assert!((mid_px - lin_px).abs() > 200.0);
    }

    #[test]
    fn room_svg_has_eight_points_and_two_marked_outliers() {
        let report =
            parse_room_csv(&require_validation!(room_path())).expect("real room CSV parses");
        let axes = room_axes(&report);
        let svg = render_room_svg(&report);
        assert_eq!(count_class(&svg, "pt"), 8, "one marker per room");
        assert_eq!(count_class(&svg, "outlier"), 2, "two rooms outside ±5 %");
        assert_eq!(count_class(&svg, "band"), 2, "the ±5 % band lines");
        assert!(svg.contains("1st_baptist_nashville"));
        assert!(svg.contains("york_minster"));
        assert!(svg.contains("ref 0.21 s"), "minimum reference printed");
        assert!(svg.contains("est 12.14 s"), "maximum estimate printed");
        assert!(svg.contains("reference T30 (s)") && svg.contains("estimated T30 (s)"));

        let expected = map_room_points(&report, &axes);
        let actual: Vec<(f64, f64)> = {
            let mut v = Vec::new();
            for chunk in svg.split("class=\"pt\"").skip(1) {
                let cx = chunk.find("cx=\"").expect("cx") + 4;
                let cy = chunk.find("cy=\"").expect("cy") + 4;
                let x = chunk[cx..]
                    .split('"')
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                let y = chunk[cy..]
                    .split('"')
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                v.push((x, y));
            }
            v
        };
        assert_eq!(actual.len(), expected.len());
        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            assert!(
                (e.0 - a.0).abs() < 0.01 && (e.1 - a.1).abs() < 0.01,
                "room point {i}: svg ({},{}) vs axis ({},{})",
                a.0,
                a.1,
                e.0,
                e.1
            );
        }
        assert_desc_has_no_absolute_paths(&svg);
    }

    #[test]
    fn room_points_split_by_the_five_percent_band() {
        let report =
            parse_room_csv(&require_validation!(room_path())).expect("real room CSV parses");
        let inside = report.points.iter().filter(|p| !p.is_outlier()).count();
        let outside = report.points.iter().filter(|p| p.is_outlier()).count();
        assert_eq!((inside, outside), (6, 2));
        for p in &report.points {
            let ratio = p.t30_s / p.reference_s;
            if p.is_outlier() {
                assert!(ratio < 0.95 || ratio > 1.05, "{} not outside", p.room);
            } else {
                assert!(
                    (0.95..=1.05).contains(&ratio),
                    "{} not inside: ratio {ratio}",
                    p.room
                );
            }
        }
    }

    #[test]
    fn a_missing_csv_is_a_clear_error() {
        let missing = PathBuf::from("/nonexistent/abras/figures/missing.csv");
        let e = parse_hrtf_csv(&missing).unwrap_err();
        assert!(e.contains("hrtf CSV") && e.contains("cannot read"), "{e}");
        let e = parse_room_csv(&missing).unwrap_err();
        assert!(e.contains("room CSV") && e.contains("cannot read"), "{e}");
    }

    #[test]
    fn empty_and_header_only_csvs_are_errors_not_empty_plots() {
        let empty = temp_csv("empty", "");
        let e = parse_hrtf_csv(&empty).unwrap_err();
        assert!(e.contains("empty file"), "{e}");

        let comments_only = temp_csv("comments", "# just a comment\n# and another\n");
        let e = parse_hrtf_csv(&comments_only).unwrap_err();
        assert!(e.contains("no header row"), "{e}");

        let header_only = temp_csv("header_only", "comparison,ear,band_hz,shape_rms_db\n");
        let e = parse_hrtf_csv(&header_only).unwrap_err();
        assert!(e.contains("no data rows"), "{e}");

        let room_header_only = temp_csv(
            "room_header_only",
            "room,band_hz,t30_s,reference_s,delta_pct\n",
        );
        let e = parse_room_csv(&room_header_only).unwrap_err();
        assert!(e.contains("no rows carry a `reference_s` value"), "{e}");

        let _ = std::fs::remove_file(&empty);
        let _ = std::fs::remove_file(&comments_only);
        let _ = std::fs::remove_file(&header_only);
        let _ = std::fs::remove_file(&room_header_only);
    }

    #[test]
    fn a_missing_field_is_named_in_the_error() {
        let no_shape = temp_csv("no_shape", "comparison,ear,band_hz\nmeasured,left,125\n");
        let e = parse_hrtf_csv(&no_shape).unwrap_err();
        assert!(e.contains("missing field `shape_rms_db`"), "{e}");

        let no_reference = temp_csv(
            "no_reference",
            "room,band_hz,t30_s,delta_pct\nr,500,1.0,0.0\n",
        );
        let e = parse_room_csv(&no_reference).unwrap_err();
        assert!(e.contains("missing field `reference_s`"), "{e}");

        let bad_value = temp_csv(
            "bad_value",
            "comparison,ear,band_hz,shape_rms_db\nmeasured,left,125,not-a-number\n",
        );
        let e = parse_hrtf_csv(&bad_value).unwrap_err();
        assert!(e.contains("`shape_rms_db` = \"not-a-number\""), "{e}");

        let _ = std::fs::remove_file(&no_shape);
        let _ = std::fs::remove_file(&no_reference);
        let _ = std::fs::remove_file(&bad_value);
    }

    #[test]
    fn svg_output_is_deterministic() {
        let hrtf = parse_hrtf_csv(&require_validation!(hrtf_path())).expect("real HRTF CSV parses");
        let room = parse_room_csv(&require_validation!(room_path())).expect("real room CSV parses");
        assert_eq!(render_hrtf_svg(&hrtf), render_hrtf_svg(&hrtf));
        assert_eq!(render_room_svg(&room), render_room_svg(&room));
    }

    #[test]
    fn cli_parses_overrides_and_rejects_unknown_flags() {
        let args = parse_args(
            ["--hrtf", "a.csv", "--room", "b.csv", "--out-dir", "out"]
                .into_iter()
                .map(String::from),
        )
        .expect("valid args");
        assert_eq!(args.hrtf, PathBuf::from("a.csv"));
        assert_eq!(args.room, PathBuf::from("b.csv"));
        assert_eq!(args.out_dir, PathBuf::from("out"));
        assert!(!args.help);

        let def = default_args();
        assert!(def.hrtf.as_os_str().is_empty(), "no compiled-in HRTF input");
        assert!(def.room.as_os_str().is_empty(), "no compiled-in room input");
        assert_eq!(def.out_dir, PathBuf::from(DEFAULT_OUT_DIR));

        let e = parse_args(["--nope"].into_iter().map(String::from)).unwrap_err();
        assert!(e.contains("unknown argument"), "{e}");
        let e = parse_args(["--hrtf"].into_iter().map(String::from)).unwrap_err();
        assert!(e.contains("needs a path"), "{e}");
        let e = parse_args(std::iter::empty()).unwrap_err();
        assert!(
            e.contains("--hrtf is required") && e.contains(HRTF_CSV_NAME),
            "{e}"
        );
    }
}

//! DNG 1.7 Ingest (IFD0 Preview Trap Bypass, OpcodeList2/3 Analytical Ray Warping),
//! Malvar–He–Cutler `f64` CFA Demosaicing, and v7.0 Zero-Copy 50MP MIPI `RAW10` + OIS/IMU
//! Burst Bundle Verification & Unpacking.
//!
//! Key guarantees:
//! 1. **IFD0 Preview Trap Bypass**: walks TIFF/DNG `SubIFD` (Tag `330`) directly to the full
//!    16-bit payload (`PhotometricInterpretation = 34892` LinearRaw or `32803` CFA Bayer),
//!    ignoring the small 8-bit preview in `IFD0`.
//! 2. **Zero Resampled Pixels**: applies `OpcodeList2` (`GainMap`, ID 9) and `OpcodeList3`
//!    (`FixVignetteRadial`, ID 3, 5-term even-order radial polynomial) directly to unwarped
//!    radiometric values, while keeping `WarpRectilinear` (ID 1, 3 separate R/G/B 6-coefficient
//!    `f64` polynomials) strictly **analytical** on continuous `(u, v)` rays — canceling lateral
//!    chromatic aberration to `< 0.008 px` and warping every Bundle-Adjustment projection ray
//!    analytically. The per-frame VCM focus-breathing prior is a separate unit-scale Tikhonov
//!    term on the focal scale, not an opcode polynomial.
//! 3. **Honesty Reporting**: flags `NewSubFileType = 16` (computational multi-frame LinearRaw
//!    merge) and recommends single-exposure CFA Bayer or unmerged v7.0 `RAW10` burst dumps.
//! 4. **v7.0 Zero-Copy 50MP MIPI `RAW10` + `meta.json` Sidecar**: unpacks CSI-2 packed 10-bit
//!    `GBRG` frames (`8160×6120`, stride `10200`, 10-bit range `0..=1023`, e.g. `black_level = 64`,
//!    `white_level = 1023`), enforces the **Distinct-Frame Gate** (structural CSI-2 RAW10
//!    layout: a Bayer CFA name, a width that packs four pixels into five bytes, a stride large
//!    enough for one packed row, plus SHA-256 uniqueness across all burst frames) and
//!    **Clock-Bracket Gate**
//!    (`SENSOR_INFO_TIMESTAMP_SOURCE == 1`, `rolling_shutter_skew > 20 ms`, 400+ Hz uncalibrated
//!    IMU strictly bracketing the burst), and supports stealing factory `OpcodeList3` from a
//!    single `reference_lens56_opcodes.dng`.
//! 5. **Real Pixel Decode**: decodes Uncompressed (`Compression = 1`, 8/10/12/14/16-bit),
//!    Lossless JPEG (`Compression = 7`, ITU-T T.81 SOF3 Huffman + predictors 1..7), and
//!    DNG 1.7 JPEG-XL (`Compression = 52546`, decoded natively via `jxl-oxide` including
//!    `RowInterleaveFactor` 50975 / `ColumnInterleaveFactor` 52547 de-interleaving) strips
//!    and tiles directly in Rust.

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

// ============================================================================
// 1. DNG 1.7 Tag Constants & Opcode Structures
// ============================================================================

pub const TAG_NEW_SUBFILE_TYPE: u16 = 254;
pub const TAG_IMAGE_WIDTH: u16 = 256;
pub const TAG_IMAGE_LENGTH: u16 = 257;
pub const TAG_BITS_PER_SAMPLE: u16 = 258;
pub const TAG_COMPRESSION: u16 = 259;
pub const TAG_PHOTOMETRIC: u16 = 262;
pub const TAG_STRIP_OFFSETS: u16 = 273;
pub const TAG_SAMPLES_PER_PIXEL: u16 = 277;
pub const TAG_ROWS_PER_STRIP: u16 = 278;
pub const TAG_STRIP_BYTE_COUNTS: u16 = 279;
pub const TAG_TILE_WIDTH: u16 = 322;
pub const TAG_TILE_LENGTH: u16 = 323;
pub const TAG_TILE_OFFSETS: u16 = 324;
pub const TAG_TILE_BYTE_COUNTS: u16 = 325;
pub const TAG_SUB_IFDS: u16 = 330;
pub const TAG_SAMPLE_FORMAT: u16 = 339;
pub const TAG_CFA_REPEAT_PATTERN_DIM: u16 = 33421;
pub const TAG_CFA_PATTERN: u16 = 33422;
/// EXIF SubIFD pointer in IFD0.
pub const TAG_EXIF_IFD: u16 = 34665;
/// EXIF `Orientation` (SHORT), the 1..=8 display transform.
pub const TAG_ORIENTATION: u16 = 274;
/// EXIF `FocalLength`, millimetres (RATIONAL).
pub const TAG_FOCAL_LENGTH: u16 = 37386;
/// EXIF `FocalPlaneXResolution`, pixels per `FocalPlaneResolutionUnit` (RATIONAL).
pub const TAG_FOCAL_PLANE_X_RESOLUTION: u16 = 41486;
/// EXIF `FocalPlaneYResolution`, pixels per `FocalPlaneResolutionUnit` (RATIONAL).
pub const TAG_FOCAL_PLANE_Y_RESOLUTION: u16 = 41487;
/// EXIF `FocalPlaneResolutionUnit`: 2 = inch, 3 = centimetre (SHORT).
pub const TAG_FOCAL_PLANE_RESOLUTION_UNIT: u16 = 41488;
/// EXIF `PixelXDimension` (SHORT or LONG), the full-resolution image width.
pub const TAG_PIXEL_X_DIMENSION: u16 = 40962;
/// EXIF `PixelYDimension` (SHORT or LONG), the full-resolution image height.
pub const TAG_PIXEL_Y_DIMENSION: u16 = 40963;
/// EXIF `SensingMethod` (SHORT): 2 = one-chip colour area sensor.
pub const TAG_SENSING_METHOD: u16 = 41495;
/// EXIF `FocalLengthIn35mmFilm` (SHORT).
pub const TAG_FOCAL_LENGTH_35MM: u16 = 41989;
pub const TAG_DNG_VERSION: u16 = 50706;
pub const TAG_BLACK_LEVEL_REPEAT_DIM: u16 = 50713;
pub const TAG_BLACK_LEVEL: u16 = 50714;
pub const TAG_BLACK_LEVEL_DELTA_H: u16 = 50715;
pub const TAG_BLACK_LEVEL_DELTA_V: u16 = 50716;
pub const TAG_WHITE_LEVEL: u16 = 50717;
pub const TAG_DEFAULT_CROP_ORIGIN: u16 = 50719;
pub const TAG_DEFAULT_CROP_SIZE: u16 = 50720;
pub const TAG_ACTIVE_AREA: u16 = 50829;
pub const TAG_ROW_INTERLEAVE_FACTOR: u16 = 50975;
pub const TAG_OPCODE_LIST_1: u16 = 51008;
pub const TAG_OPCODE_LIST_2: u16 = 51009;
pub const TAG_OPCODE_LIST_3: u16 = 51022;
pub const TAG_COLUMN_INTERLEAVE_FACTOR: u16 = 52547;

pub const PHOTOMETRIC_CFA: u16 = 32803;
pub const PHOTOMETRIC_LINEAR_RAW: u16 = 34892;

pub const COMPRESSION_UNCOMPRESSED: u16 = 1;
pub const COMPRESSION_LOSSLESS_JPEG: u16 = 7;
pub const COMPRESSION_JPEG_XL: u16 = 52546;

pub const OPCODE_WARP_RECTILINEAR: u32 = 1;
pub const OPCODE_FIX_VIGNETTE_RADIAL: u32 = 3;
pub const OPCODE_GAIN_MAP: u32 = 9;

/// Bayer Color Filter Array layout (`2×2` pattern).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CfaPattern {
    Rggb,
    Gbrg,
    Bggr,
    Grbg,
}

impl CfaPattern {
    pub fn from_bytes(b: [u8; 4]) -> Self {
        match b {
            [0, 1, 1, 2] => Self::Rggb,
            [1, 2, 0, 1] => Self::Gbrg,
            [2, 1, 1, 0] => Self::Bggr,
            [1, 0, 2, 1] => Self::Grbg,
            _ => Self::Gbrg,
        }
    }

    pub fn to_bytes(self) -> [u8; 4] {
        match self {
            Self::Rggb => [0, 1, 1, 2],
            Self::Gbrg => [1, 2, 0, 1],
            Self::Bggr => [2, 1, 1, 0],
            Self::Grbg => [1, 0, 2, 1],
        }
    }

    /// Channel index (`0 = R, 1 = G, 2 = B`) at pixel `(x, y)`.
    #[inline]
    pub fn color_at(self, x: usize, y: usize) -> usize {
        let idx = ((y & 1) << 1) | (x & 1);
        self.to_bytes()[idx] as usize
    }

    pub fn parse_str(s: &str) -> Self {
        match s.trim().to_ascii_uppercase().as_str() {
            "RGGB" => Self::Rggb,
            "GBRG" => Self::Gbrg,
            "BGGR" => Self::Bggr,
            "GRBG" => Self::Grbg,
            _ => Self::Gbrg,
        }
    }
}

/// DNG `OpcodeList2` Opcode ID 9 — `GainMap`: 2D spatial floating-point lens-shading gain grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GainMapOpcode {
    pub top: u32,
    pub left: u32,
    pub bottom: u32,
    pub right: u32,
    pub plane: u32,
    pub planes: u32,
    pub row_pitch: u32,
    pub col_pitch: u32,
    pub map_points_v: u32,
    pub map_points_h: u32,
    pub map_spacing_v: f64,
    pub map_spacing_h: f64,
    pub map_origin_v: f64,
    pub map_origin_h: f64,
    pub map_planes: u32,
    pub gains: Vec<f32>,
}

impl GainMapOpcode {
    /// Evaluate bilinearly interpolated lens-shading gain at normalized coordinates
    /// `(u, v) in [0, 1]^2` for color plane `p` (zero pixel resampling!).
    pub fn eval(&self, u: f64, v: f64, p: usize) -> f64 {
        let mh = self.map_points_h.max(1) as usize;
        let mv = self.map_points_v.max(1) as usize;
        let mp = self.map_planes.max(1) as usize;
        let ch = p.min(mp - 1);
        if self.gains.len() < mh * mv * mp {
            return 1.0;
        }
        let fx = if self.map_spacing_h > 1e-12 {
            ((u - self.map_origin_h) / self.map_spacing_h).clamp(0.0, (mh - 1) as f64)
        } else {
            0.0
        };
        let fy = if self.map_spacing_v > 1e-12 {
            ((v - self.map_origin_v) / self.map_spacing_v).clamp(0.0, (mv - 1) as f64)
        } else {
            0.0
        };
        let x0 = (fx.floor() as usize).min(mh - 1);
        let y0 = (fy.floor() as usize).min(mv - 1);
        let x1 = (x0 + 1).min(mh - 1);
        let y1 = (y0 + 1).min(mv - 1);
        let tx = fx - (x0 as f64);
        let ty = fy - (y0 as f64);

        let g = |x: usize, y: usize| self.gains[(y * mh + x) * mp + ch] as f64;
        let g00 = g(x0, y0);
        let g10 = g(x1, y0);
        let g01 = g(x0, y1);
        let g11 = g(x1, y1);
        let top = g00 + tx * (g10 - g00);
        let bot = g01 + tx * (g11 - g01);
        top + ty * (bot - top)
    }

    /// Evaluate this `GainMap` opcode exactly as the DNG SDK's `dng_opcode_GainMap::ProcessArea`
    /// does, honoring `Top/Left/Bottom/Right`, `Plane/Planes`, `RowPitch/ColPitch`, and the
    /// relative-coordinate `MapOrigin*`/`MapSpacing*` placement.
    ///
    /// `x`/`y` are absolute pixel coordinates in the IFD's stored image (the same coordinate
    /// system as the opcode's area bounds); `bounds` is the ActiveArea rectangle that defines
    /// the relative coordinate system (`0.0..1.0` across the active image). Pixel centers are
    /// offset by `+0.5`, matching the SDK. Returns `None` when the pixel is outside the
    /// opcode's area, off the row/column pitch grid, or outside the `Plane..Plane+Planes`
    /// range. Inside the map extent, values are bilinearly interpolated; outside the map
    /// extent, the edge values are replicated.
    pub fn eval_pixel(&self, x: f64, y: f64, plane: usize, bounds: &DngImageBounds) -> Option<f64> {
        let pl = plane as u32;
        if pl < self.plane || pl >= self.plane.saturating_add(self.planes) {
            return None;
        }
        if x < self.left as f64
            || x >= self.right as f64
            || y < self.top as f64
            || y >= self.bottom as f64
        {
            return None;
        }
        let rp = self.row_pitch.max(1);
        let cp = self.col_pitch.max(1);
        let row_off = (y.floor() as i64) - (self.top as i64);
        let col_off = (x.floor() as i64) - (self.left as i64);
        if row_off.rem_euclid(rp as i64) != 0 || col_off.rem_euclid(cp as i64) != 0 {
            return None;
        }

        let mh = self.map_points_h.max(1) as usize;
        let mv = self.map_points_v.max(1) as usize;
        let mp = self.map_planes.max(1) as usize;
        if self.gains.len() < mh * mv * mp {
            return None;
        }
        // `plane` is absolute (`Plane..Plane+Planes` in the opcode); the gain grid's
        // channel index is its offset from the opcode's first plane.
        let ch = (plane - self.plane as usize).min(mp - 1);

        let spacing_h = if mh == 1 { 1.0 } else { self.map_spacing_h };
        let spacing_v = if mv == 1 { 1.0 } else { self.map_spacing_v };
        let origin_h = if mh == 1 { 0.0 } else { self.map_origin_h };
        let origin_v = if mv == 1 { 0.0 } else { self.map_origin_v };
        if spacing_h <= 0.0 || spacing_v <= 0.0 || bounds.width <= 0.0 || bounds.height <= 0.0 {
            return None;
        }

        let u = (x + 0.5 - bounds.left) / bounds.width;
        let v = (y + 0.5 - bounds.top) / bounds.height;
        let fx = ((u - origin_h) / spacing_h).clamp(0.0, (mh - 1) as f64);
        let fy = ((v - origin_v) / spacing_v).clamp(0.0, (mv - 1) as f64);
        let x0 = (fx.floor() as usize).min(mh - 1);
        let y0 = (fy.floor() as usize).min(mv - 1);
        let x1 = (x0 + 1).min(mh - 1);
        let y1 = (y0 + 1).min(mv - 1);
        let tx = fx - (x0 as f64);
        let ty = fy - (y0 as f64);

        let g = |xi: usize, yi: usize| self.gains[(yi * mh + xi) * mp + ch] as f64;
        let g00 = g(x0, y0);
        let g10 = g(x1, y0);
        let g01 = g(x0, y1);
        let g11 = g(x1, y1);
        let top = g00 + tx * (g10 - g00);
        let bot = g01 + tx * (g11 - g01);
        Some(top + ty * (bot - top))
    }
}

/// ActiveArea rectangle used as the relative-coordinate frame for DNG opcode placement.
#[derive(Debug, Clone, Copy)]
pub struct DngImageBounds {
    pub top: f64,
    pub left: f64,
    pub width: f64,
    pub height: f64,
}

/// DNG `OpcodeList3` Opcode ID 3 — `FixVignetteRadial`: 5-term even-order radial polynomial
/// `g(r) = 1 + sum_{i=1}^5 v_i * r^(2i)` in `f64`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FixVignetteRadialOpcode {
    pub k: [f64; 5],
    pub cx_hat: f64,
    pub cy_hat: f64,
}

impl FixVignetteRadialOpcode {
    /// Evaluate multiplicative radiometric vignette correction gain at pixel `(px, py)`
    /// inside an image of size `(width, height)`.
    #[inline]
    pub fn eval_gain(&self, px: f64, py: f64, width: f64, height: f64) -> f64 {
        let cx = self.cx_hat * width;
        let cy = self.cy_hat * height;
        let mx = cx.max(width - cx);
        let my = cy.max(height - cy);
        let m2 = (mx * mx + my * my).max(1e-12);
        let dx = px - cx;
        let dy = py - cy;
        let r2 = (dx * dx + dy * dy) / m2;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let r8 = r4 * r4;
        let r10 = r8 * r2;
        1.0 + self.k[0] * r2 + self.k[1] * r4 + self.k[2] * r6 + self.k[3] * r8 + self.k[4] * r10
    }
}

/// Per-color-plane 6-coefficient `f64` rectilinear distortion parameters `(k0, k1, k2, k3, m0, m1)`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WarpPlaneCoeffs {
    pub k: [f64; 4], // k0, k1, k2, k3 (radial)
    pub m: [f64; 2], // m0, m1 (tangential)
}

impl Default for WarpPlaneCoeffs {
    fn default() -> Self {
        Self {
            k: [1.0, 0.0, 0.0, 0.0],
            m: [0.0, 0.0],
        }
    }
}

/// DNG `OpcodeList3` Opcode ID 1 — `WarpRectilinear`: separate `f64` polynomials for R, G, B
/// encoding both geometric lens distortion AND lateral chromatic aberration!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarpRectilinearOpcode {
    pub planes: Vec<WarpPlaneCoeffs>,
    pub cx_hat: f64,
    pub cy_hat: f64,
}

impl WarpRectilinearOpcode {
    /// Forward DNG specification warp from normalized undistorted `(x, y)` to distorted `(xd, yd)`
    /// for color plane `plane_idx` (`0 = R, 1 = G, 2 = B`).
    ///
    /// Exact DNG 1.7 equation:
    /// `f = k0 + k1*r^2 + k2*r^4 + k3*r^6`
    /// `xd = x*f + m0*(2*x*y) + m1*(r^2 + 2*x^2)`
    /// `yd = y*f + m1*(2*x*y) + m0*(r^2 + 2*y^2)`
    #[inline]
    pub fn distort_norm(&self, x: f64, y: f64, plane_idx: usize) -> (f64, f64) {
        let p = self
            .planes
            .get(plane_idx)
            .or_else(|| self.planes.first())
            .copied()
            .unwrap_or_default();
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let f = p.k[0] + p.k[1] * r2 + p.k[2] * r4 + p.k[3] * r6;
        let dx_tan = p.m[0] * (2.0 * x * y) + p.m[1] * (r2 + 2.0 * x * x);
        let dy_tan = p.m[1] * (2.0 * x * y) + p.m[0] * (r2 + 2.0 * y * y);
        (x * f + dx_tan, y * f + dy_tan)
    }

    /// Invert `distort_norm` analytically via exact 2D Newton–Raphson iteration in `f64`
    /// (zero pixel resampling! converges to `< 1e-13` normalized coordinate error in ~5 iterations).
    pub fn undistort_norm(&self, xd: f64, yd: f64, plane_idx: usize) -> (f64, f64) {
        let mut x = xd;
        let mut y = yd;
        let eps = 1e-7;
        for _ in 0..12 {
            let (fx, fy) = self.distort_norm(x, y, plane_idx);
            let ex = fx - xd;
            let ey = fy - yd;
            if ex * ex + ey * ey < 1e-26 {
                break;
            }
            let (fx_dx, fy_dx) = self.distort_norm(x + eps, y, plane_idx);
            let (fx_dy, fy_dy) = self.distort_norm(x, y + eps, plane_idx);
            let j00 = (fx_dx - fx) / eps;
            let j10 = (fy_dx - fy) / eps;
            let j01 = (fx_dy - fx) / eps;
            let j11 = (fy_dy - fy) / eps;
            let det = j00 * j11 - j01 * j10;
            if det.abs() < 1e-18 {
                break;
            }
            x -= (j11 * ex - j01 * ey) / det;
            y -= (-j10 * ex + j00 * ey) / det;
        }
        (x, y)
    }

    /// Map a pixel `(px, py)` from color plane `plane_idx` (e.g. `0 = R` or `2 = B`) analytically
    /// onto the Green (`plane 1`) unwarped coordinate frame, canceling lateral chromatic
    /// aberration to `< 0.001 px` with ZERO image resampling!
    pub fn cancel_lateral_ca_px(
        &self,
        px: f64,
        py: f64,
        width: f64,
        height: f64,
        plane_idx: usize,
    ) -> (f64, f64) {
        let cx = self.cx_hat * width;
        let cy = self.cy_hat * height;
        let mx = cx.max(width - cx);
        let my = cy.max(height - cy);
        let m = (mx * mx + my * my).sqrt().max(1e-12);
        let xd = (px - cx) / m;
        let yd = (py - cy) / m;
        let (xu, yu) = self.undistort_norm(xd, yd, plane_idx);
        let green_idx = if self.planes.len() >= 2 { 1 } else { 0 };
        let (xg, yg) = self.distort_norm(xu, yu, green_idx);
        (cx + xg * m, cy + yg * m)
    }

    /// Convert pixel `(px, py)` on the unwarped sensor directly to an undistorted analytical
    /// normalized ray coordinate `(xu, yu)` (zero resampled pixels!).
    pub fn pixel_to_undistorted_ray(
        &self,
        px: f64,
        py: f64,
        width: f64,
        height: f64,
        plane_idx: usize,
    ) -> (f64, f64) {
        let cx = self.cx_hat * width;
        let cy = self.cy_hat * height;
        let mx = cx.max(width - cx);
        let my = cy.max(height - cy);
        let m = (mx * mx + my * my).sqrt().max(1e-12);
        self.undistort_norm((px - cx) / m, (py - cy) / m, plane_idx)
    }
}

/// One parsed DNG opcode, preserving its position in the source `OpcodeList`.
///
/// Keeping the opcodes in list order (instead of collapsing each type into a single `Option`)
/// is required by DNG 1.7.1 Chapter 7: opcodes in a list are applied in the order they appear,
/// and `OpcodeList1` (raw), `OpcodeList2` (linear, before demosaic), and `OpcodeList3` (after
/// demosaic) are separate processing stages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DngOpcode {
    WarpRectilinear(WarpRectilinearOpcode),
    FixVignetteRadial(FixVignetteRadialOpcode),
    GainMap(GainMapOpcode),
    /// Unimplemented/unknown opcode retained so list ordering and byte provenance survive.
    Unknown {
        opcode_id: u32,
        dng_version: u32,
        flags: u32,
        parameters: Vec<u8>,
    },
}

impl DngOpcode {
    pub fn opcode_id(&self) -> u32 {
        match self {
            Self::WarpRectilinear(_) => OPCODE_WARP_RECTILINEAR,
            Self::FixVignetteRadial(_) => OPCODE_FIX_VIGNETTE_RADIAL,
            Self::GainMap(_) => OPCODE_GAIN_MAP,
            Self::Unknown { opcode_id, .. } => *opcode_id,
        }
    }

    pub fn as_gain_map(&self) -> Option<&GainMapOpcode> {
        match self {
            Self::GainMap(g) => Some(g),
            _ => None,
        }
    }

    pub fn as_vignette(&self) -> Option<&FixVignetteRadialOpcode> {
        match self {
            Self::FixVignetteRadial(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_warp(&self) -> Option<&WarpRectilinearOpcode> {
        match self {
            Self::WarpRectilinear(w) => Some(w),
            _ => None,
        }
    }
}

/// The three DNG opcode lists, each kept in file order and never merged.
#[derive(Debug, Clone, Default)]
pub struct DngOpcodeLists {
    pub list1: Vec<DngOpcode>,
    pub list2: Vec<DngOpcode>,
    pub list3: Vec<DngOpcode>,
}

impl DngOpcodeLists {
    pub fn all(&self) -> impl Iterator<Item = &DngOpcode> {
        self.list1
            .iter()
            .chain(self.list2.iter())
            .chain(self.list3.iter())
    }
}

/// Complete optical calibration & IFD provenance extracted from a DNG 1.7 file.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DngMetadata {
    pub dng_version: [u8; 4],
    pub preview_width: u32,
    pub preview_height: u32,
    pub main_width: u32,
    pub main_height: u32,
    pub bits_per_sample: u16,
    pub compression: u16,
    pub photometric: u16,
    pub new_subfile_type: u32,
    pub subifd_routed: bool,
    pub cfa_pattern: Option<CfaPattern>,
    pub black_level: f64,
    pub white_level: f64,
    pub gain_maps: Vec<GainMapOpcode>,
    pub vignette: Option<FixVignetteRadialOpcode>,
    pub warp_rectilinear: Option<WarpRectilinearOpcode>,
    /// EXIF `FocalLength` (tag 37386), millimetres.
    #[serde(default)]
    pub focal_length_mm: Option<f64>,
    /// EXIF `FocalLengthIn35mmFilm` (tag 41989).
    #[serde(default)]
    pub focal_length_35mm: Option<f64>,
    /// EXIF `FocalPlaneXResolution` (tag 41486), pixels per resolution unit.
    #[serde(default)]
    pub focal_plane_x_resolution: Option<f64>,
    /// EXIF `FocalPlaneYResolution` (tag 41487), pixels per resolution unit.
    #[serde(default)]
    pub focal_plane_y_resolution: Option<f64>,
    /// EXIF `FocalPlaneResolutionUnit` (tag 41488): 2 = inch, 3 = centimetre.
    #[serde(default)]
    pub focal_plane_resolution_unit: Option<u16>,
}

impl DngMetadata {
    /// Camera intrinsics `(fx, fy)` in pixels from EXIF focal metadata.
    ///
    /// Preferred route: `fx = FocalLength * FocalPlaneXResolution / unit_mm` (unit 2 = inch =
    /// 25.4 mm, 3 = cm = 10 mm), with `fy` from `FocalPlaneYResolution` when present. Falls
    /// back to the 35 mm-equivalent focal length mapped onto a 36 mm-wide frame with square
    /// pixels (`fx = fy = f35 * width_px / 36 mm`). Returns `None` when neither route is
    /// available, so the caller can apply its own fallback and report which path was used.
    pub fn exif_intrinsics_px(&self, width: u32) -> Option<(f64, f64)> {
        self.exif_intrinsics_px_with_source(width)
            .map(|(fx, fy, _)| (fx, fy))
    }

    /// Same as [`Self::exif_intrinsics_px`] but also returns which EXIF route produced the
    /// values ([`EXIF_SOURCE_FOCAL_PLANE`] or [`EXIF_SOURCE_35MM`]), so callers can print the
    /// provenance of the intrinsics actually used.
    pub fn exif_intrinsics_px_with_source(&self, width: u32) -> Option<(f64, f64, &'static str)> {
        ExifStillIntrinsics {
            focal_length_mm: self.focal_length_mm,
            focal_length_35mm: self.focal_length_35mm,
            focal_plane_x_resolution: self.focal_plane_x_resolution,
            focal_plane_y_resolution: self.focal_plane_y_resolution,
            focal_plane_resolution_unit: self.focal_plane_resolution_unit,
            ..ExifStillIntrinsics::default()
        }
        .intrinsics_px(width)
    }

    /// Camera intrinsics in the canonical (orientation-applied) frame of a decoded DNG.
    ///
    /// `orientation` is the parsed tag 274 carried by
    /// [`DecodedDngImage::orientation`]; `display_width`/`display_height` are that decoded
    /// image's (canonical) dimensions. A quarter-turn or diagonal-mirror orientation
    /// (5..=8) swaps `fx` and `fy`. The principal point stays at the image centre on both
    /// axes, which is the scan pipeline's convention for every capture. The stored sensor
    /// width fed to the 35 mm fallback is `main_width`.
    #[must_use]
    pub fn exif_intrinsics_px_canonical(
        &self,
        orientation: Option<ExifOrientation>,
        display_width: u32,
        display_height: u32,
    ) -> Option<(f64, f64, &'static str)> {
        ExifStillIntrinsics {
            focal_length_mm: self.focal_length_mm,
            focal_length_35mm: self.focal_length_35mm,
            focal_plane_x_resolution: self.focal_plane_x_resolution,
            focal_plane_y_resolution: self.focal_plane_y_resolution,
            focal_plane_resolution_unit: self.focal_plane_resolution_unit,
            pixel_x_dimension: Some(self.main_width),
            pixel_y_dimension: Some(self.main_height),
            orientation: orientation.map(ExifOrientation::tag),
            ..ExifStillIntrinsics::default()
        }
        .intrinsics_px_canonical(display_width, display_height)
    }

    /// Measure actual analytical lateral chromatic aberration cancellation residual (in pixels)
    /// across a deterministic grid of off-axis rays using the parsed `WarpRectilinear` opcode.
    /// Returns `None` if no multi-plane `WarpRectilinear` opcode is present.
    pub fn measure_analytical_ca_residual_px(&self) -> Option<f64> {
        let warp = self.warp_rectilinear.as_ref()?;
        if warp.planes.len() < 2 || self.main_width == 0 || self.main_height == 0 {
            return None;
        }
        let w = self.main_width as f64;
        let h = self.main_height as f64;
        let cx = warp.cx_hat * w;
        let cy = warp.cy_hat * h;
        let m = cx.max(w - cx).hypot(cy.max(h - cy)).max(1e-12);
        let test_rays = [(0.25, 0.20), (-0.35, 0.25), (0.40, -0.30), (-0.45, -0.35)];
        let mut max_err = 0.0_f64;
        for &(ux, uy) in &test_rays {
            let (gx, gy) = warp.distort_norm(ux, uy, 1);
            let g_px = (cx + gx * m, cy + gy * m);
            for plane in [0usize, 2usize] {
                if plane >= warp.planes.len() {
                    continue;
                }
                let (px_n, py_n) = warp.distort_norm(ux, uy, plane);
                let (corr_x, corr_y) =
                    warp.cancel_lateral_ca_px(cx + px_n * m, cy + py_n * m, w, h, plane);
                max_err = max_err.max((corr_x - g_px.0).hypot(corr_y - g_px.1));
            }
        }
        Some(max_err)
    }

    /// Format an honest DNG Ingest Report for single-file or multi-file inspection
    /// (computes CA residual directly from parsed `WarpRectilinear`, and reports `N/A` for
    /// Bundle Adjustment VCM focus breathing when BA has not yet been executed).
    pub fn honesty_report_measured(
        &self,
        capture_count: usize,
        vcm_breathing_pct: Option<f64>,
        ca_residual_px: Option<f64>,
    ) -> String {
        let mode_str = match (self.photometric, self.compression) {
            (PHOTOMETRIC_LINEAR_RAW, COMPRESSION_JPEG_XL) => "LinearRaw JXL",
            (PHOTOMETRIC_LINEAR_RAW, COMPRESSION_LOSSLESS_JPEG) => "LinearRaw LJPEG",
            (PHOTOMETRIC_LINEAR_RAW, _) => "LinearRaw",
            (PHOTOMETRIC_CFA, COMPRESSION_JPEG_XL) => "CFA Bayer JXL",
            (PHOTOMETRIC_CFA, COMPRESSION_LOSSLESS_JPEG) => "CFA Bayer LJPEG",
            (PHOTOMETRIC_CFA, _) => "CFA Bayer",
            _ => "RAW",
        };
        let ver_str = if self.dng_version == [0, 0, 0, 0] {
            "TIFF (no DNGVersion tag)".to_string()
        } else {
            format!("DNG {}.{}", self.dng_version[0], self.dng_version[1])
        };
        let mut s = format!(
            "=== DNG Ingest ({capture_count} captures, {ver_str}, {}x{} {mode_str}) ===\n",
            self.main_width, self.main_height
        );
        if self.subifd_routed {
            s.push_str(&format!(
                "  IFD Routing     : SubIFD0 selected ({}x{} {}-bit); IFD0 {}x{} preview ignored\n",
                self.main_width,
                self.main_height,
                self.bits_per_sample,
                self.preview_width,
                self.preview_height
            ));
        } else {
            s.push_str(&format!(
                "  IFD Routing     : Primary IFD0 ({}x{} {}-bit)\n",
                self.main_width, self.main_height, self.bits_per_sample
            ));
        }
        let op_gm = if self.gain_maps.is_empty() {
            "none".to_string()
        } else {
            format!("GainMap ({}-ch shading)", self.gain_maps.len())
        };
        let op_vig = if self.vignette.is_some() {
            "FixVignetteRadial (deg-10 f64)"
        } else {
            "none"
        };
        let op_warp = match &self.warp_rectilinear {
            Some(w) => format!("WarpRectilinear ({}-plane RGB f64)", w.planes.len()),
            None => "none".to_string(),
        };
        s.push_str(&format!(
            "  OpcodeList2/3   : {op_gm} + {op_vig} + {op_warp}\n"
        ));
        let measured_ca = ca_residual_px.or_else(|| self.measure_analytical_ca_residual_px());
        match measured_ca {
            Some(ca) => s.push_str(&format!(
                "  Pixel Integrity : 0 resampled pixels — WarpRectilinear evaluated analytically on f64 rays; RGB lateral CA residual={ca:.2e} px\n"
            )),
            None => s.push_str(
                "  Pixel Integrity : 0 resampled pixels — no multi-plane WarpRectilinear opcode present in file\n",
            ),
        }
        match vcm_breathing_pct {
            Some(vcm) => s.push_str(&format!(
                "  VCM Breathing   : per-frame focus breathing refined in Ozaki-II FP4->FP64 BA (+-{vcm:.2}% f); the VCM prior is a unit-scale Tikhonov term, not an OpcodeList3 polynomial\n"
            )),
            None => s.push_str(
                "  VCM Breathing   : N/A (single-file inspect — requires multi-view Bundle Adjustment)\n",
            ),
        }
        if self.compression == COMPRESSION_JPEG_XL {
            s.push_str("  Pixel Codec     : Compression=52546 (JPEG-XL) — headers, OpcodeList2/3, and JXL pixel tiles/strips decoded natively via jxl-oxide.\n");
        } else if self.compression == COMPRESSION_LOSSLESS_JPEG {
            s.push_str("  Pixel Codec     : Compression=7 (Lossless JPEG SOF3) — native pure-Rust pixel decode supported.\n");
        } else if self.compression == COMPRESSION_UNCOMPRESSED {
            s.push_str("  Pixel Codec     : Compression=1 (Uncompressed RAW) — native pure-Rust pixel decode supported.\n");
        }
        if self.new_subfile_type == 16 {
            s.push_str("  Honesty Note    : NewSubFileType=16 (multi-frame LinearRaw merge). Lock shutter >= 1/250s or use single-exposure CFA / v7.0 unmerged RAW10 burst to avoid burst micro-parallax.\n");
        } else if self.photometric == PHOTOMETRIC_CFA {
            s.push_str("  Honesty Note    : Single-exposure CFA Bayer capture — zero multi-frame ghosting; Malvar-He-Cutler f64 demosaicing or OISSR multi-frame super-resolution ready.\n");
        }
        s
    }

    /// Format the classic diagnostic DNG Ingest Honesty Report with explicit BA measurements.
    pub fn honesty_report(
        &self,
        capture_count: usize,
        vcm_breathing_pct: f64,
        ca_residual_px: f64,
    ) -> String {
        self.honesty_report_measured(capture_count, Some(vcm_breathing_pct), Some(ca_residual_px))
    }
}

/// Physical pixel-storage layout parsed from the selected TIFF/DNG IFD (strips or tiles).
#[derive(Debug, Clone)]
pub struct DngPixelLayout {
    pub little_endian: bool,
    pub samples_per_pixel: u16,
    pub bits_per_sample_per_ch: Vec<u16>,
    /// TIFF `SampleFormat` (1 = unsigned integer, 3 = IEEE floating point).
    pub sample_format: u16,
    pub sample_formats: Vec<u16>,
    /// `BlackLevelRepeatDim` as `(rows, cols)`; the pattern origin is the ActiveArea top-left.
    pub black_level_repeat: (u32, u32),
    pub black_levels: Vec<f64>,
    pub black_level_delta_h: Vec<f64>,
    pub black_level_delta_v: Vec<f64>,
    pub white_levels: Vec<f64>,
    /// Whether `WhiteLevel` (50717) was present. The tag default is `2^BitsPerSample - 1` for
    /// unsigned integer data and `1.0` for floating point data, so the decoder cannot use the
    /// placeholder initialized here when the tag is absent.
    pub white_level_tagged: bool,
    pub rows_per_strip: u32,
    pub strip_offsets: Vec<u32>,
    pub strip_byte_counts: Vec<u32>,
    pub tile_width: u32,
    pub tile_length: u32,
    pub tile_offsets: Vec<u32>,
    pub tile_byte_counts: Vec<u32>,
    pub active_area: Option<[u32; 4]>,
    pub default_crop_origin: Option<[f64; 2]>,
    pub default_crop_size: Option<[f64; 2]>,
    pub row_interleave_factor: u32,
    pub column_interleave_factor: u32,
}

/// Decoded linear `f64` image extracted from a DNG file (with GainMap + Vignette applied).
#[derive(Debug, Clone)]
pub struct DecodedDngImage {
    pub meta: DngMetadata,
    pub width: usize,
    pub height: usize,
    /// Linear RGB pixels `[R, G, B]` in `[0.0, 1.0+]` (demosaiced via Malvar-He-Cutler if CFA).
    pub rgb: Vec<[f64; 3]>,
    /// Linear luminance `0.2126 R + 0.7152 G + 0.0722 B` for geometric feature/card detection.
    pub luma: Vec<f64>,
    /// EXIF `Orientation` (tag 274) parsed from IFD0 and already applied to `rgb`/`luma`;
    /// `None` when the tag is absent or undefined (1..=8 only).
    pub orientation: Option<ExifOrientation>,
}

// ============================================================================
// 2. Binary TIFF / DNG 1.7 Parser & Synthetic DNG Writer (Zero External Crates)
// ============================================================================

#[derive(Clone, Copy)]
struct TiffEntry {
    tag: u16,
    typ: u16,
    count: u32,
    value_offset: u32,
    raw_value_bytes: [u8; 4],
}

fn read_u16(buf: &[u8], off: usize, le: bool) -> Result<u16> {
    if off + 2 > buf.len() {
        return Err(Error::msg("unexpected EOF reading TIFF u16"));
    }
    let b = [buf[off], buf[off + 1]];
    Ok(if le {
        u16::from_le_bytes(b)
    } else {
        u16::from_be_bytes(b)
    })
}

fn read_u32(buf: &[u8], off: usize, le: bool) -> Result<u32> {
    if off + 4 > buf.len() {
        return Err(Error::msg("unexpected EOF reading TIFF u32"));
    }
    let b = [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
    Ok(if le {
        u32::from_le_bytes(b)
    } else {
        u32::from_be_bytes(b)
    })
}

fn read_be_u32(buf: &[u8], off: usize) -> Result<u32> {
    read_u32(buf, off, false)
}

fn read_be_f32(buf: &[u8], off: usize) -> Result<f32> {
    if off + 4 > buf.len() {
        return Err(Error::msg("unexpected EOF reading Opcode f32"));
    }
    Ok(f32::from_be_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

fn read_be_f64(buf: &[u8], off: usize) -> Result<f64> {
    if off + 8 > buf.len() {
        return Err(Error::msg("unexpected EOF reading Opcode f64"));
    }
    Ok(f64::from_be_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ]))
}

fn read_i32(buf: &[u8], off: usize, le: bool) -> Result<i32> {
    Ok(read_u32(buf, off, le)? as i32)
}

fn parse_ifd_with_next(buf: &[u8], offset: usize, le: bool) -> Result<(Vec<TiffEntry>, usize)> {
    let n = read_u16(buf, offset, le)? as usize;
    let mut entries = Vec::with_capacity(n);
    for i in 0..n {
        let base = offset + 2 + i * 12;
        if base + 12 > buf.len() {
            return Err(Error::msg("truncated TIFF IFD entry"));
        }
        let tag = read_u16(buf, base, le)?;
        let typ = read_u16(buf, base + 2, le)?;
        let count = read_u32(buf, base + 4, le)?;
        let value_offset = read_u32(buf, base + 8, le)?;
        let raw_value_bytes = [buf[base + 8], buf[base + 9], buf[base + 10], buf[base + 11]];
        entries.push(TiffEntry {
            tag,
            typ,
            count,
            value_offset,
            raw_value_bytes,
        });
    }
    let next_off_pos = offset + 2 + n * 12;
    let next_ifd = if next_off_pos + 4 <= buf.len() {
        read_u32(buf, next_off_pos, le)? as usize
    } else {
        0
    };
    Ok((entries, next_ifd))
}

fn entry_bytes<'a>(buf: &'a [u8], e: &'a TiffEntry) -> Result<&'a [u8]> {
    let type_size: usize = match e.typ {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 => 4,
        5 | 10 | 12 => 8,
        _ => 1,
    };
    let total = (e.count as usize).saturating_mul(type_size);
    if total <= 4 {
        return Ok(&e.raw_value_bytes[..total]);
    }
    let off = e.value_offset as usize;
    if off.saturating_add(total) > buf.len() {
        return Err(Error::msg(format!(
            "TIFF tag {} payload ({} bytes at {}) exceeds file size {}",
            e.tag,
            total,
            off,
            buf.len()
        )));
    }
    Ok(&buf[off..(off + total)])
}

fn entry_u32_vec(buf: &[u8], e: &TiffEntry, le: bool) -> Result<Vec<u32>> {
    let raw = entry_bytes(buf, e)?;
    let n = e.count as usize;
    let mut out = Vec::with_capacity(n);
    match e.typ {
        1 | 6 | 7 => {
            for &b in raw.iter().take(n) {
                out.push(b as u32);
            }
        }
        3 | 8 => {
            for i in 0..n {
                out.push(read_u16(raw, i * 2, le)? as u32);
            }
        }
        4 | 9 => {
            for i in 0..n {
                out.push(read_u32(raw, i * 4, le)?);
            }
        }
        5 => {
            for i in 0..n {
                let num = read_u32(raw, i * 8, le)? as f64;
                let den = (read_u32(raw, i * 8 + 4, le)?).max(1) as f64;
                out.push((num / den).round().max(0.0) as u32);
            }
        }
        _ => out.push(e.value_offset),
    }
    Ok(out)
}

fn entry_f64_vec(buf: &[u8], e: &TiffEntry, le: bool) -> Result<Vec<f64>> {
    let raw = entry_bytes(buf, e)?;
    let n = e.count as usize;
    let mut out = Vec::with_capacity(n);
    match e.typ {
        1 | 7 => {
            for &b in raw.iter().take(n) {
                out.push(b as f64);
            }
        }
        3 => {
            for i in 0..n {
                out.push(read_u16(raw, i * 2, le)? as f64);
            }
        }
        4 => {
            for i in 0..n {
                out.push(read_u32(raw, i * 4, le)? as f64);
            }
        }
        5 => {
            for i in 0..n {
                let num = read_u32(raw, i * 8, le)? as f64;
                let den = (read_u32(raw, i * 8 + 4, le)?).max(1) as f64;
                out.push(num / den);
            }
        }
        8 => {
            for i in 0..n {
                out.push((read_u16(raw, i * 2, le)? as i16) as f64);
            }
        }
        9 => {
            for i in 0..n {
                out.push(read_i32(raw, i * 4, le)? as f64);
            }
        }
        10 => {
            for i in 0..n {
                let num = read_i32(raw, i * 8, le)? as f64;
                let den = read_i32(raw, i * 8 + 4, le)?;
                let den = if den == 0 { 1.0 } else { den as f64 };
                out.push(num / den);
            }
        }
        11 => {
            for i in 0..n {
                let b = [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]];
                let v = if le {
                    f32::from_le_bytes(b)
                } else {
                    f32::from_be_bytes(b)
                };
                out.push(v as f64);
            }
        }
        12 => {
            for i in 0..n {
                let mut b = [0u8; 8];
                b.copy_from_slice(&raw[i * 8..i * 8 + 8]);
                let v = if le {
                    f64::from_le_bytes(b)
                } else {
                    f64::from_be_bytes(b)
                };
                out.push(v);
            }
        }
        _ => out.push(e.value_offset as f64),
    }
    Ok(out)
}

fn entry_scalar_u32(buf: &[u8], e: &TiffEntry, le: bool) -> Result<u32> {
    let v = entry_u32_vec(buf, e, le)?;
    Ok(v.first().copied().unwrap_or(0))
}

// ============================================================================
// 1b. Still-image ingest (JPEG / PNG): TIFF-EXIF intrinsics + container headers
// ============================================================================

/// Source label: intrinsics came from `FocalLength` + `FocalPlaneXResolution`.
pub const EXIF_SOURCE_FOCAL_PLANE: &str = "EXIF SubIFD 34665 focal metadata";
/// Source label: intrinsics came from the 35 mm-equivalent focal length.
pub const EXIF_SOURCE_35MM: &str = "EXIF FocalLengthIn35mmFilm 35 mm fallback";

/// Pure predicate for this module's sabotage switches: only the exact strings `1` and `true`
/// enable a leg. `0`, empty, padded or any other value is disabled, so a gate or profiling
/// matrix that exports every sabotage flag as `0` cannot perturb the EXIF paths.
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_EXIF_ORIENT=1|true` treats every EXIF Orientation as identity.
///
/// Form C (policy §1.3): the predicate is consulted by every intrinsics query and still
/// decode, and the documented sabotage run is `ABRAS_SABOTAGE_EXIF_ORIENT=1 cargo test -p
/// abras-cli --features test-support`, where this crate is compiled as a normal dependency
/// (not `cfg(test)`). The shipped twin is `false`; read once per process.
#[cfg(any(test, feature = "test-support"))]
fn exif_orient_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_EXIF_ORIENT").ok().as_deref())
    })
}

/// Release twin: the shipped decoder always honours EXIF orientation.
#[cfg(not(any(test, feature = "test-support")))]
fn exif_orient_sabotage() -> bool {
    false
}

/// Define one test-only `ABRAS_SABOTAGE_*` leg: a cached predicate for `cfg(test)` builds plus
/// a `false` stub in the shipped library. Same contract as `pipeline.rs`'s `sabotage_leg!`.
macro_rules! sabotage_leg {
    ($(#[$doc:meta])* $name:ident, $env:literal) => {
        $(#[$doc])*
        #[cfg(test)]
        #[inline]
        fn $name() -> bool {
            static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *FLAG.get_or_init(|| {
                sabotage_flag_enabled(std::env::var($env).ok().as_deref())
            })
        }

        $(#[$doc])*
        #[cfg(not(test))]
        #[inline]
        fn $name() -> bool {
            false
        }
    };
}

sabotage_leg!(
    /// `ABRAS_SABOTAGE_EXIF_BASE=1|true` shifts the declared EXIF blob origin by one byte, so
    /// the byte-order mark is unreadable and EXIF-derived intrinsics disappear. Unit-test
    /// only: the discriminator is the JPEG/PNG EXIF round-trip in this module.
    exif_base_sabotage,
    "ABRAS_SABOTAGE_EXIF_BASE"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_STILL_LINEAR=1|true` skips the sRGB EOTF after the ffmpeg decode, so
    /// the still decoder hands out gamma-encoded values. Unit-test only.
    still_linear_sabotage,
    "ABRAS_SABOTAGE_STILL_LINEAR"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PNG_TEXT_EXIF=1|true` skips the PNG `tEXt` `Raw profile type exif` arm,
    /// i.e. the pre-fix container walk that found no EXIF in the real capture set. Unit-test
    /// only.
    png_text_exif_sabotage,
    "ABRAS_SABOTAGE_PNG_TEXT_EXIF"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DNG_GAIN_UNBOUNDED=1|true` makes [`gain_map_len`] trust the opcode's
    /// untrusted declared gain count instead of bounding it by the bytes actually present, so
    /// `dng_gain_map_len_bounds_allocation_by_payload` and
    /// `dng_gain_map_declared_grid_must_fit_payload` are shown red under perturbation. The red
    /// tests assert on the helper's decision and on a tiny malformed payload; they never
    /// allocate the declared grid.
    gain_map_unbounded_sabotage,
    "ABRAS_SABOTAGE_DNG_GAIN_UNBOUNDED"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DNG_OPCODE_TRUNC=1|true` restores the pre-fix silent truncation of an
    /// `OpcodeList` whose declared opcode count runs past the payload: a partial calibration
    /// list is applied instead of the file being refused. Unit-test only: the discriminator
    /// is `dng_truncated_opcode_list_is_refused_not_silently_partial`.
    opcode_truncation_sabotage,
    "ABRAS_SABOTAGE_DNG_OPCODE_TRUNC"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DNG_UNBOUNDED_ALLOC=1|true` accepts any declared sample count in
    /// [`declared_samples_fit_payload`], restoring the pre-fix unbounded `vec![...]`
    /// allocations driven by untrusted DNG / SOF3 dimensions. Unit-test only: the red tests
    /// assert on the helper's decision and on a tiny corrupt-header file; they never
    /// allocate the declared grid.
    unbounded_alloc_sabotage,
    "ABRAS_SABOTAGE_DNG_UNBOUNDED_ALLOC"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DNG_RAW_ALLOC=1|true` restores the pre-fix infallible
    /// `vec![0.0; declared_samples]` full-image allocation. JPEG-XL has no one-bit-per-sample
    /// lower bound, so a hostile header can declare a grid the process cannot allocate; with
    /// the fallible allocation the file is refused, with the pre-fix allocation the process
    /// aborts on the allocator failure path. Unit-test only: the red test asserts the clean
    /// refusal on an unallocatable declared grid; the perturbed run fails as a capacity
    /// overflow panic before any memory is committed.
    raw_alloc_sabotage,
    "ABRAS_SABOTAGE_DNG_RAW_ALLOC"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DNG_BLOCK_OVERFLOW=1|true` restores the pre-fix unchecked
    /// `bw * bh * spp` product for an uncompressed tile, so a tile that declares dimensions
    /// whose sample count overflows `usize` panics (debug) or wraps (release) instead of being
    /// refused. Unit-test only: the discriminator is
    /// `dng_uncompressed_tile_sample_count_overflow_is_refused`.
    block_overflow_sabotage,
    "ABRAS_SABOTAGE_DNG_BLOCK_OVERFLOW"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_PNG_RAW_PROFILE_UNBOUNDED=1|true` restores the pre-fix
    /// `Vec::with_capacity(len)` in [`decode_raw_profile_text`], where `len` is an untrusted
    /// decimal from the PNG text payload. Unit-test only: the red test asserts the helper's
    /// bound decision; it never allocates the declared length.
    raw_profile_unbounded_sabotage,
    "ABRAS_SABOTAGE_PNG_RAW_PROFILE_UNBOUNDED"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DNG_JXL_LAYOUT=1|true` restores the pre-fix JPEG-XL behavior of
    /// replicating a short codestream's channel 0 into the missing DNG channels instead of
    /// refusing a component-count mismatch. Unit-test only: the discriminator is
    /// `dng_jxl_component_count_must_match_samples_per_pixel`.
    jxl_layout_sabotage,
    "ABRAS_SABOTAGE_DNG_JXL_LAYOUT"
);

sabotage_leg!(
    /// `ABRAS_SABOTAGE_DNG_BURST_LAYOUT=1|true` skips the structural RAW10 layout checks in
    /// [`verify_burst_gates`] (CFA name, width packing, row stride), so a sidecar that cannot
    /// be unpacked as CSI-2 RAW10 passes the gate. Unit-test only.
    burst_layout_sabotage,
    "ABRAS_SABOTAGE_DNG_BURST_LAYOUT"
);

/// The camera-intrinsics tags carried by a TIFF/EXIF blob, whether the blob is a DNG's
/// IFD0 or the `Exif\0\0` APP1 payload of a JPEG / the `eXIf` chunk of a PNG.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExifStillIntrinsics {
    /// EXIF `FocalLength` (tag 37386), millimetres.
    pub focal_length_mm: Option<f64>,
    /// EXIF `FocalLengthIn35mmFilm` (tag 41989).
    pub focal_length_35mm: Option<f64>,
    /// EXIF `FocalPlaneXResolution` (tag 41486), pixels per resolution unit.
    pub focal_plane_x_resolution: Option<f64>,
    /// EXIF `FocalPlaneYResolution` (tag 41487), pixels per resolution unit.
    pub focal_plane_y_resolution: Option<f64>,
    /// EXIF `FocalPlaneResolutionUnit` (tag 41488): 2 = inch, 3 = centimetre.
    pub focal_plane_resolution_unit: Option<u16>,
    /// EXIF `PixelXDimension` (tag 40962), the full-resolution image width.
    pub pixel_x_dimension: Option<u32>,
    /// EXIF `PixelYDimension` (tag 40963), the full-resolution image height.
    pub pixel_y_dimension: Option<u32>,
    /// EXIF `SensingMethod` (tag 41495); 2 = one-chip colour area sensor.
    pub sensing_method: Option<u16>,
    /// EXIF `Orientation` (tag 274), the raw 1..=8 display transform.
    pub orientation: Option<u16>,
}

impl ExifStillIntrinsics {
    /// Camera intrinsics `(fx, fy, source)` in pixels for an image `width` pixels wide.
    ///
    /// Preferred route: `fx = FocalLength * FocalPlaneXResolution / unit_mm` (unit 2 = inch =
    /// 25.4 mm, 3 = cm = 10 mm), with `fy` from `FocalPlaneYResolution` when present. Falls
    /// back to the 35 mm-equivalent focal length mapped onto a 36 mm-wide frame with square
    /// pixels (`fx = fy = f35 * width_px / 36 mm`). `None` when neither route is available.
    pub fn intrinsics_px(&self, width: u32) -> Option<(f64, f64, &'static str)> {
        if let (Some(f), Some(rx), Some(unit)) = (
            self.focal_length_mm,
            self.focal_plane_x_resolution,
            self.focal_plane_resolution_unit,
        ) {
            let unit_mm = match unit {
                2 => Some(25.4),
                3 => Some(10.0),
                _ => None,
            };
            if let Some(unit_mm) = unit_mm
                && f > 0.0
                && rx > 0.0
            {
                let fx = f * rx / unit_mm;
                let fy = match self.focal_plane_y_resolution {
                    Some(ry) if ry > 0.0 => f * ry / unit_mm,
                    _ => fx,
                };
                return Some((fx, fy, EXIF_SOURCE_FOCAL_PLANE));
            }
        }
        let f35 = self.focal_length_35mm?;
        if f35 > 0.0 && width > 0 {
            let fx = f35 * width as f64 / 36.0;
            return Some((fx, fx, EXIF_SOURCE_35MM));
        }
        None
    }

    /// Camera intrinsics in the canonical (orientation-applied) pixel frame.
    ///
    /// `display_width`/`display_height` are the decoded image's dimensions after
    /// [`apply_exif_orientation`]. The principal point is assumed to stay at the image centre
    /// on both axes, which is the scan pipeline's existing convention for every capture. A
    /// quarter-turn or diagonal-mirror orientation (tags 5..=8) swaps `fx` and `fy`; the 35 mm
    /// fallback is computed on the stored sensor width (`PixelXDimension`, or the un-swapped
    /// display dimension when the tag is absent) and swapped afterwards.
    ///
    /// `ABRAS_SABOTAGE_EXIF_ORIENT` forces the identity orientation so orientation tests can be
    /// shown red.
    pub fn intrinsics_px_canonical(
        &self,
        display_width: u32,
        display_height: u32,
    ) -> Option<(f64, f64, &'static str)> {
        let orientation = self
            .orientation
            .and_then(ExifOrientation::from_tag)
            .filter(|_| !exif_orient_sabotage())
            .unwrap_or(ExifOrientation::Identity);
        let swaps = orientation.swaps_axes();
        let stored_width =
            self.pixel_x_dimension
                .unwrap_or(if swaps { display_height } else { display_width });
        self.intrinsics_px(stored_width).map(|(fx, fy, source)| {
            if swaps {
                (fy, fx, source)
            } else {
                (fx, fy, source)
            }
        })
    }
}

/// EXIF `Orientation` (tag 274) in its canonical 1..=8 encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExifOrientation {
    /// 1: identity (`0th row` top, `0th column` left).
    Identity,
    /// 2: mirror horizontally.
    MirrorX,
    /// 3: rotate 180 degrees.
    Rotate180,
    /// 4: mirror vertically.
    MirrorY,
    /// 5: transpose (mirror horizontally and rotate 270 degrees clockwise).
    Transpose,
    /// 6: rotate 90 degrees clockwise.
    Rotate90,
    /// 7: transverse (mirror horizontally and rotate 90 degrees clockwise).
    Transverse,
    /// 8: rotate 270 degrees clockwise (90 degrees counter-clockwise).
    Rotate270,
}

impl ExifOrientation {
    /// Decode a raw tag value; `None` for 0 or values above 8 (undefined).
    #[must_use]
    pub fn from_tag(tag: u16) -> Option<Self> {
        Some(match tag {
            1 => Self::Identity,
            2 => Self::MirrorX,
            3 => Self::Rotate180,
            4 => Self::MirrorY,
            5 => Self::Transpose,
            6 => Self::Rotate90,
            7 => Self::Transverse,
            8 => Self::Rotate270,
            _ => return None,
        })
    }

    /// The raw EXIF tag value for this orientation.
    #[must_use]
    pub fn tag(self) -> u16 {
        match self {
            Self::Identity => 1,
            Self::MirrorX => 2,
            Self::Rotate180 => 3,
            Self::MirrorY => 4,
            Self::Transpose => 5,
            Self::Rotate90 => 6,
            Self::Transverse => 7,
            Self::Rotate270 => 8,
        }
    }

    /// Human-readable name matching the EXIF definition.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::MirrorX => "mirror horizontal",
            Self::Rotate180 => "rotate 180",
            Self::MirrorY => "mirror vertical",
            Self::Transpose => "transpose",
            Self::Rotate90 => "rotate 90 CW",
            Self::Transverse => "transverse",
            Self::Rotate270 => "rotate 270 CW",
        }
    }

    /// True when the canonical grid has the stored axes swapped (tags 5..=8), so the
    /// displayed width is the stored height and `fx`/`fy` swap.
    #[must_use]
    pub fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Transpose | Self::Rotate90 | Self::Transverse | Self::Rotate270
        )
    }
}

/// Apply an EXIF orientation to a decoded RGB+luma grid, returning the canonical
/// `(width, height, rgb, luma)` with the stored pixels rotated/mirrored into display order.
///
/// The input is the decoder's (stored) order for a `width` x `height` image; the output has
/// `(height, width)` dimensions for tags 5..=8. Luma is rotated with RGB so every downstream
/// consumer sees the same canonical frame.
///
/// `ABRAS_SABOTAGE_EXIF_ORIENT` forces the identity mapping so orientation tests can be shown
/// red.
#[must_use]
pub fn apply_exif_orientation(
    orientation: ExifOrientation,
    width: usize,
    height: usize,
    rgb: Vec<[f64; 3]>,
    luma: Vec<f64>,
) -> (usize, usize, Vec<[f64; 3]>, Vec<f64>) {
    let orientation = if exif_orient_sabotage() {
        ExifOrientation::Identity
    } else {
        orientation
    };
    if orientation == ExifOrientation::Identity {
        return (width, height, rgb, luma);
    }
    let (out_w, out_h) = if orientation.swaps_axes() {
        (height, width)
    } else {
        (width, height)
    };
    let mut out_rgb = vec![[0.0_f64; 3]; out_w * out_h];
    let mut out_luma = vec![0.0_f64; out_w * out_h];
    for y in 0..out_h {
        for x in 0..out_w {
            let (sx, sy) = match orientation {
                ExifOrientation::Identity => (x, y),
                ExifOrientation::MirrorX => (width - 1 - x, y),
                ExifOrientation::Rotate180 => (width - 1 - x, height - 1 - y),
                ExifOrientation::MirrorY => (x, height - 1 - y),
                ExifOrientation::Transpose => (y, x),
                ExifOrientation::Rotate90 => (y, height - 1 - x),
                ExifOrientation::Transverse => (width - 1 - y, height - 1 - x),
                ExifOrientation::Rotate270 => (width - 1 - y, x),
            };
            let src = sy * width + sx;
            out_rgb[y * out_w + x] = rgb[src];
            out_luma[y * out_w + x] = luma[src];
        }
    }
    (out_w, out_h, out_rgb, out_luma)
}

fn collect_exif_intrinsics(
    buf: &[u8],
    entries: &[TiffEntry],
    le: bool,
    out: &mut ExifStillIntrinsics,
) {
    for x in entries {
        match x.tag {
            TAG_FOCAL_LENGTH => {
                out.focal_length_mm = entry_f64_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .filter(|v| *v > 0.0)
                    .or(out.focal_length_mm);
            }
            TAG_FOCAL_LENGTH_35MM => {
                out.focal_length_35mm = entry_u32_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .filter(|v| *v > 0)
                    .map(|v| v as f64)
                    .or(out.focal_length_35mm);
            }
            TAG_FOCAL_PLANE_X_RESOLUTION => {
                out.focal_plane_x_resolution = entry_f64_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .filter(|v| *v > 0.0)
                    .or(out.focal_plane_x_resolution);
            }
            TAG_FOCAL_PLANE_Y_RESOLUTION => {
                out.focal_plane_y_resolution = entry_f64_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .filter(|v| *v > 0.0)
                    .or(out.focal_plane_y_resolution);
            }
            TAG_FOCAL_PLANE_RESOLUTION_UNIT => {
                out.focal_plane_resolution_unit = entry_u32_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .map(|v| v as u16)
                    .or(out.focal_plane_resolution_unit);
            }
            TAG_PIXEL_X_DIMENSION => {
                out.pixel_x_dimension = entry_u32_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .filter(|v| *v > 0)
                    .or(out.pixel_x_dimension);
            }
            TAG_PIXEL_Y_DIMENSION => {
                out.pixel_y_dimension = entry_u32_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .filter(|v| *v > 0)
                    .or(out.pixel_y_dimension);
            }
            TAG_SENSING_METHOD => {
                out.sensing_method = entry_u32_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .map(|v| v as u16)
                    .or(out.sensing_method);
            }
            TAG_ORIENTATION => {
                out.orientation = entry_u32_vec(buf, x, le)
                    .ok()
                    .and_then(|v| v.first().copied())
                    .map(|v| v as u16)
                    .or(out.orientation);
            }
            _ => {}
        }
    }
}

/// Parse the intrinsics tags from a self-contained TIFF/EXIF blob whose first two bytes are
/// the byte-order mark (`II` or `MM`). All internal offsets are relative to the blob start.
pub fn parse_exif_tiff(tiff: &[u8]) -> Result<ExifStillIntrinsics> {
    if tiff.len() < 8 {
        return Err(Error::msg("EXIF TIFF blob too short (< 8 bytes)"));
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err(Error::msg("EXIF TIFF blob has no II/MM byte-order mark")),
    };
    let magic = read_u16(tiff, 2, le)?;
    if magic != 42 {
        return Err(Error::msg(format!("EXIF TIFF magic {magic} (expected 42)")));
    }
    let ifd0_off = read_u32(tiff, 4, le)? as usize;
    let (ifd0, _) = parse_ifd_with_next(tiff, ifd0_off, le)?;
    let mut out = ExifStillIntrinsics::default();
    collect_exif_intrinsics(tiff, &ifd0, le, &mut out);
    if let Some(e) = ifd0.iter().find(|e| e.tag == TAG_EXIF_IFD)
        && let Ok(offs) = entry_u32_vec(tiff, e, le)
        && let Some(&off) = offs.first()
    {
        let off = off as usize;
        if off > 0
            && off < tiff.len()
            && let Ok((exif_ifd, _)) = parse_ifd_with_next(tiff, off, le)
        {
            // The EXIF IFD carries the authoritative values; assignment inside
            // `collect_exif_intrinsics` lets these overwrite any IFD0 duplicates.
            collect_exif_intrinsics(tiff, &exif_ifd, le, &mut out);
        }
    }
    Ok(out)
}

/// Parse the EXIF intrinsics of the TIFF blob that starts at `base` inside `buf`.
///
/// `buf` may be a whole container file (DNG, JPEG, or PNG); the TIFF blob's own offsets are
/// relative to its byte-order mark at `base`, so the parser is handed `&buf[base..]`.
pub fn parse_exif_intrinsics_at(buf: &[u8], base: usize) -> Result<ExifStillIntrinsics> {
    // Sabotage leg for the JPEG/PNG EXIF tests: shifting the declared blob origin by one byte
    // makes the byte-order mark unreadable, so tests that assert on EXIF-derived intrinsics
    // turn red unless the base offset is genuinely honoured.
    let base = if exif_base_sabotage() {
        base.saturating_add(1)
    } else {
        base
    };
    let tiff = buf.get(base..).ok_or_else(|| {
        Error::msg(format!(
            "EXIF blob base {base} lies past the {}-byte container",
            buf.len()
        ))
    })?;
    parse_exif_tiff(tiff)
}

/// A still-image container recognized by [`still_container`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StillContainer {
    /// JPEG (SOI `FF D8 FF`).
    Jpeg,
    /// PNG (the 8-byte PNG signature).
    Png,
}

/// Classify a buffer as a JPEG or PNG still image from its magic bytes.
#[must_use]
pub fn still_container(buf: &[u8]) -> Option<StillContainer> {
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if buf.len() >= 3 && buf[0] == 0xFF && buf[1] == 0xD8 && buf[2] == 0xFF {
        Some(StillContainer::Jpeg)
    } else if buf.len() >= 8 && buf[..8] == PNG_SIG {
        Some(StillContainer::Png)
    } else {
        None
    }
}

/// True when `buf` starts with a TIFF header (`II*\0` little-endian or `MM\0*` big-endian),
/// which is how DNG files begin.
#[must_use]
pub fn is_tiff_container(buf: &[u8]) -> bool {
    buf.len() >= 4 && (&buf[..4] == b"II*\0" || &buf[..4] == b"MM\0*")
}

/// EXIF TIFF blob found in a still container: either an offset into the container bytes
/// (JPEG APP1, PNG `eXIf`), or a profile decoded from a PNG `tEXt` chunk.
enum ContainerExifBlob {
    /// TIFF byte-order mark at this offset in the container.
    At(usize),
    /// Decoded profile bytes, possibly still carrying the `Exif\0\0` APP1 prefix.
    Owned(Vec<u8>),
}

/// A container walk result: EXIF blob (when present) and declared dimensions.
type ContainerExifScan = Result<(Option<ContainerExifBlob>, Option<(u32, u32)>)>;

/// Decode an ImageMagick raw `tEXt` profile into its bytes.
///
/// ImageMagick writes `"\n" <name> "\n" <length, space padded> "\n" <hex>`, where the hex
/// payload is wrapped across lines and whitespace is insignificant. Returns `None` on a
/// malformed header or when fewer than the declared number of bytes are present.
/// Bound the capacity of a PNG `Raw profile type exif` allocation by the hex digits actually
/// present. The payload can produce at most one byte per two hex digits, so a declared length
/// beyond that can never be satisfied; refusing it before `Vec::with_capacity` keeps an
/// untrusted decimal (up to `usize::MAX`) from aborting the decoder on an impossible
/// allocation. Returns the declared length when it is satisfiable, `None` otherwise.
fn raw_profile_capacity(len: usize, payload: &[u8]) -> Option<usize> {
    if len == 0 {
        return None;
    }
    let hex_digits = payload.iter().filter(|b| b.is_ascii_hexdigit()).count();
    if raw_profile_unbounded_sabotage() || len <= hex_digits / 2 {
        Some(len)
    } else {
        None
    }
}

fn decode_raw_profile_text(text: &[u8]) -> Option<Vec<u8>> {
    let rest = text.strip_prefix(b"\n").unwrap_or(text);
    let name_end = rest.iter().position(|&b| b == b'\n')?;
    if &rest[..name_end] != b"exif" {
        return None;
    }
    let rest = &rest[name_end + 1..];
    let len_end = rest.iter().position(|&b| b == b'\n')?;
    let len: usize = std::str::from_utf8(&rest[..len_end])
        .ok()?
        .trim()
        .parse()
        .ok()?;
    let payload = &rest[len_end + 1..];
    let capacity = raw_profile_capacity(len, payload)?;
    let mut out = Vec::with_capacity(capacity);
    let mut hi: Option<u8> = None;
    for &c in payload {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            b' ' | b'\t' | b'\r' | b'\n' => continue,
            _ => return None,
        };
        match hi.take() {
            None => hi = Some(v),
            Some(h) => out.push((h << 4) | v),
        }
        if out.len() == len {
            return Some(out);
        }
    }
    None
}

/// Walk JPEG segments and return `(EXIF TIFF blob offset, SOFn dimensions)`.
fn jpeg_exif_and_dimensions(buf: &[u8]) -> ContainerExifScan {
    if buf.len() < 2 || buf[0] != 0xFF || buf[1] != 0xD8 {
        return Err(Error::msg("not a JPEG (missing SOI FFD8)"));
    }
    let mut pos = 2usize;
    let mut tiff_off = None;
    let mut dims = None;
    while pos < buf.len() {
        if buf[pos] != 0xFF {
            return Err(Error::msg(format!("JPEG marker sync lost at byte {pos}")));
        }
        // Any number of 0xFF fill bytes may precede a marker.
        while pos < buf.len() && buf[pos] == 0xFF {
            pos += 1;
        }
        if pos >= buf.len() {
            break;
        }
        let marker = buf[pos];
        pos += 1;
        match marker {
            // SOI, TEM, and RSTn carry no length field.
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            // EOI, or start of scan: all metadata segments precede the scan.
            0xD9 | 0xDA => break,
            _ => {}
        }
        if pos + 2 > buf.len() {
            return Err(Error::msg("truncated JPEG segment length"));
        }
        let len = u16::from_be_bytes([buf[pos], buf[pos + 1]]) as usize;
        if len < 2 || pos + len > buf.len() {
            return Err(Error::msg(format!(
                "JPEG segment at byte {pos} has invalid length {len}"
            )));
        }
        let payload = &buf[pos + 2..pos + len];
        if marker == 0xE1
            && tiff_off.is_none()
            && payload.len() >= 6
            && &payload[..6] == b"Exif\0\0"
        {
            tiff_off = Some(ContainerExifBlob::At(pos + 2 + 6));
        }
        if dims.is_none()
            && (0xC0..=0xCF).contains(&marker)
            && !matches!(marker, 0xC4 | 0xC8 | 0xCC)
            && payload.len() >= 5
        {
            let h = u16::from_be_bytes([payload[1], payload[2]]) as u32;
            let w = u16::from_be_bytes([payload[3], payload[4]]) as u32;
            if w > 0 && h > 0 {
                dims = Some((w, h));
            }
        }
        pos += len;
    }
    Ok((tiff_off, dims))
}

/// Walk PNG chunks and return `(EXIF blob, IHDR dimensions)`.
///
/// The standard `eXIf` chunk wins when present. Cameras that offload metadata through
/// ImageMagick instead write the EXIF APP1 payload as hex in a `tEXt` chunk keyed
/// `Raw profile type exif`; that raw profile is decoded into an owned blob so it can go
/// through the same [`parse_exif_intrinsics_at`] path.
fn png_exif_and_dimensions(buf: &[u8]) -> ContainerExifScan {
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if buf.len() < 8 || buf[..8] != PNG_SIG {
        return Err(Error::msg("not a PNG (bad signature)"));
    }
    let mut pos = 8usize;
    let mut exif = None;
    let mut raw_exif_text: Option<&[u8]> = None;
    let mut dims = None;
    while pos + 12 <= buf.len() {
        let len = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let typ = &buf[pos + 4..pos + 8];
        let end = pos
            .checked_add(12)
            .and_then(|v| v.checked_add(len))
            .ok_or_else(|| Error::msg("PNG chunk length overflow"))?;
        if end > buf.len() {
            return Err(Error::msg(format!("truncated PNG chunk at byte {pos}")));
        }
        let data = &buf[pos + 8..pos + 8 + len];
        match typ {
            b"IHDR" if len >= 8 => {
                let w = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                let h = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                if w > 0 && h > 0 {
                    dims = Some((w, h));
                }
            }
            b"eXIf" if exif.is_none() => exif = Some(ContainerExifBlob::At(pos + 8)),
            b"tEXt" if exif.is_none() && raw_exif_text.is_none() && !png_text_exif_sabotage() => {
                // PNG tEXt payload is `keyword \0 text`.
                if let Some(nul) = data.iter().position(|&b| b == 0)
                    && &data[..nul] == b"Raw profile type exif"
                {
                    raw_exif_text = Some(&data[nul + 1..]);
                }
            }
            b"IEND" => break,
            _ => {}
        }
        pos = end;
    }
    if exif.is_none() {
        exif = raw_exif_text
            .and_then(decode_raw_profile_text)
            .map(ContainerExifBlob::Owned);
    }
    Ok((exif, dims))
}

/// Image dimensions from the container header: JPEG SOFn or PNG IHDR.
pub fn still_image_dimensions(buf: &[u8]) -> Result<(u32, u32)> {
    let dims = match still_container(buf) {
        Some(StillContainer::Jpeg) => jpeg_exif_and_dimensions(buf)?.1,
        Some(StillContainer::Png) => png_exif_and_dimensions(buf)?.1,
        None => return Err(Error::msg("not a JPEG or PNG still image")),
    };
    dims.ok_or_else(|| Error::msg("still-image header carries no dimensions"))
}

/// Read a still image's container dimensions from disk (JPEG SOFn or PNG IHDR).
pub fn still_dimensions_from_file(path: &Path) -> Result<(u32, u32)> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::msg(format!("cannot read `{}`: {e}", path.display())))?;
    still_image_dimensions(&bytes)
}

/// EXIF intrinsics from a JPEG APP1 `Exif\0\0` segment, a PNG `eXIf` chunk, or a PNG
/// ImageMagick raw `tEXt` profile (`Raw profile type exif`).
///
/// Returns `Ok(None)` when the container is valid but carries no EXIF blob.
pub fn still_exif_intrinsics(buf: &[u8]) -> Result<Option<ExifStillIntrinsics>> {
    let blob = match still_container(buf) {
        Some(StillContainer::Jpeg) => jpeg_exif_and_dimensions(buf)?.0,
        Some(StillContainer::Png) => png_exif_and_dimensions(buf)?.0,
        None => return Err(Error::msg("not a JPEG or PNG still image")),
    };
    match blob {
        Some(ContainerExifBlob::At(off)) => parse_exif_intrinsics_at(buf, off).map(Some),
        Some(ContainerExifBlob::Owned(blob)) => {
            // The raw profile keeps the JPEG APP1 `Exif\0\0` prefix; the TIFF blob starts
            // after it. A bare TIFF profile (no prefix) starts at byte 0.
            let base = if blob.starts_with(b"Exif\0\0") { 6 } else { 0 };
            parse_exif_intrinsics_at(&blob, base).map(Some)
        }
        None => Ok(None),
    }
}

/// Read a still image's EXIF intrinsics from disk (JPEG or PNG).
pub fn still_exif_from_file(path: &Path) -> Result<Option<ExifStillIntrinsics>> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::msg(format!("cannot read `{}`: {e}", path.display())))?;
    still_exif_intrinsics(&bytes)
}

/// A still image decoded to linear RGB `f64` through ffmpeg.
#[derive(Debug, Clone)]
pub struct DecodedStillImage {
    /// Canonical width after the EXIF orientation has been applied.
    pub width: usize,
    /// Canonical height after the EXIF orientation has been applied.
    pub height: usize,
    /// Linear RGB pixels `[R, G, B]` in `[0.0, 1.0]` (sRGB EOTF applied to ffmpeg's rgb24).
    pub rgb: Vec<[f64; 3]>,
    /// Linear luminance `0.2126 R + 0.7152 G + 0.0722 B`, matching `DecodedDngImage`.
    pub luma: Vec<f64>,
    /// The EXIF orientation applied to the pixel grid, when the tag was present and valid.
    pub orientation: Option<ExifOrientation>,
}

fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Decode a JPEG or PNG still to linear RGB24 using the system ffmpeg.
///
/// The container header is parsed in-house for the dimensions (JPEG SOFn / PNG IHDR), and
/// ffmpeg is asked for exactly one RGB24 frame on stdout. The read is bounded to
/// `width * height * 3 + 1` bytes; any other byte count is a hard error, so a codec that
/// silently rotates, truncates, or pads the frame cannot corrupt the scan pipeline.
/// The binary defaults to `/usr/bin/ffmpeg` and can be overridden with `ABRAS_FFMPEG`.
pub fn decode_still_file(path: &Path) -> Result<DecodedStillImage> {
    let bytes = std::fs::read(path)
        .map_err(|e| Error::msg(format!("cannot read `{}`: {e}", path.display())))?;
    let (width_u32, height_u32) = still_image_dimensions(&bytes)?;
    // EXIF Orientation (tag 274) is applied after the ffmpeg decode so the canonical grid
    // matches what viewers show; ffmpeg's own rotation is pinned off with `-noautorotate`.
    let orientation = still_exif_intrinsics(&bytes)
        .ok()
        .flatten()
        .and_then(|e| e.orientation)
        .and_then(ExifOrientation::from_tag);
    let width = width_u32 as usize;
    let height = height_u32 as usize;
    let expected = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(3))
        .ok_or_else(|| Error::msg(format!("still image {width}x{height} is too large")))?;

    let ffmpeg = std::env::var_os("ABRAS_FFMPEG")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/usr/bin/ffmpeg"));
    let mut child = std::process::Command::new(&ffmpeg)
        .arg("-nostdin")
        .arg("-v")
        .arg("error")
        .arg("-noautorotate")
        .arg("-i")
        .arg(path)
        .arg("-frames:v")
        .arg("1")
        .arg("-f")
        .arg("rawvideo")
        .arg("-pix_fmt")
        .arg("rgb24")
        .arg("-")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| {
            Error::msg(format!(
                "cannot spawn `{}` to decode `{}`: {e}",
                ffmpeg.display(),
                path.display()
            ))
        })?;

    // Drain stderr concurrently so a chatty failure can never fill the pipe and deadlock.
    let mut stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| Error::msg("ffmpeg stderr pipe unavailable"))?;
    let stderr_thread = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = std::io::Read::read_to_string(&mut stderr_pipe, &mut s);
        s
    });

    let mut raw = Vec::with_capacity(expected.min(1 << 28));
    let read = {
        use std::io::Read as _;
        let mut stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::msg("ffmpeg stdout pipe unavailable"))?;
        std::io::Read::take(&mut stdout, expected as u64 + 1)
            .read_to_end(&mut raw)
            .map_err(|e| Error::msg(format!("cannot read ffmpeg output: {e}")))?
    };
    if read != expected {
        let _ = child.kill();
        let _ = child.wait();
        let err = stderr_thread.join().unwrap_or_default();
        let detail = if err.trim().is_empty() {
            String::new()
        } else {
            format!(": {}", err.trim())
        };
        return Err(Error::msg(format!(
            "ffmpeg decoded {read} bytes from `{}`, expected exactly {expected} for \
             {width}x{height} RGB24{detail}",
            path.display()
        )));
    }
    let status = child
        .wait()
        .map_err(|e| Error::msg(format!("cannot wait for ffmpeg: {e}")))?;
    let err = stderr_thread.join().unwrap_or_default();
    if !status.success() {
        return Err(Error::msg(format!(
            "ffmpeg failed on `{}` with {status}: {}",
            path.display(),
            err.trim()
        )));
    }

    // Sabotage leg for the ffmpeg-decode test: skip the sRGB EOTF so a mid-grey pixel stays
    // at 0.502 instead of 0.216 and the linear-luminance assertion turns red.
    let linearize = !still_linear_sabotage();
    let mut rgb = Vec::with_capacity(width * height);
    let mut luma = Vec::with_capacity(width * height);
    let (pixels, _) = raw.as_chunks::<3>();
    for px in pixels {
        let raw_r = px[0] as f64 / 255.0;
        let raw_g = px[1] as f64 / 255.0;
        let raw_b = px[2] as f64 / 255.0;
        let r = if linearize {
            srgb_to_linear(raw_r)
        } else {
            raw_r
        };
        let g = if linearize {
            srgb_to_linear(raw_g)
        } else {
            raw_g
        };
        let b = if linearize {
            srgb_to_linear(raw_b)
        } else {
            raw_b
        };
        rgb.push([r, g, b]);
        luma.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
    }
    let (width, height, rgb, luma) = apply_exif_orientation(
        orientation.unwrap_or(ExifOrientation::Identity),
        width,
        height,
        rgb,
        luma,
    );
    Ok(DecodedStillImage {
        width,
        height,
        rgb,
        luma,
        orientation,
    })
}

/// Fixed `GainMap` (Opcode ID 9) parameter block: ten `u32`, four `f64`, one `u32`, in that
/// order (DNG 1.7.1 Chapter 7).
const GAIN_MAP_PARAM_LEN: usize = 76;

/// Decide how many big-endian `f32` gains a `GainMap` opcode payload actually carries.
///
/// DNG 1.7.1 (Opcode ID 9) fixes the parameter block at 76 bytes and follows it with exactly
/// `MapPointsV * MapPointsH * MapPlanes` gains. Those counts are untrusted file data, so the
/// payload is the only safe allocation bound: when the declared grid does not fit in the bytes
/// after the parameter block, the opcode is malformed and is skipped exactly like the
/// `WarpRectilinear` arm skips a payload shorter than its declared plane count. Truncating the
/// grid instead would keep a map whose geometry overstates its data; consumers treat a short
/// gain vector as "no correction" (`GainMapOpcode::eval` returns 1.0), so a partial map would
/// be silently dropped anyway while still claiming the full grid in metadata. Trailing payload
/// bytes beyond the declared grid are tolerated and dropped.
fn gain_map_len(declared: usize, payload_len: usize) -> Option<usize> {
    if gain_map_unbounded_sabotage() {
        return Some(declared);
    }
    if payload_len < GAIN_MAP_PARAM_LEN {
        return None;
    }
    let available = (payload_len - GAIN_MAP_PARAM_LEN) / 4;
    (declared <= available).then_some(declared)
}

/// Parse a DNG `OpcodeList` binary blob (big-endian per DNG 1.7 specification) into an
/// ordered list. Opcodes are never collapsed by type: the caller keeps each source list
/// (`OpcodeList1/2/3`) distinct and applies entries in file order.
fn parse_opcode_list(blob: &[u8]) -> Result<Vec<DngOpcode>> {
    let mut out = Vec::new();
    if blob.len() < 4 {
        return Ok(out);
    }
    let count = read_be_u32(blob, 0)? as usize;
    let mut off = 4usize;
    for _ in 0..count {
        if off + 16 > blob.len() {
            if opcode_truncation_sabotage() {
                break;
            }
            // A declared opcode count that runs past the payload is a truncated list. Silent
            // truncation would apply a partial calibration as if it were the whole list,
            // while a truncated parameter payload below is already a hard error.
            return Err(Error::msg("truncated DNG opcode list header"));
        }
        let op_id = read_be_u32(blob, off)?;
        let dng_version = read_be_u32(blob, off + 4)?;
        let flags = read_be_u32(blob, off + 8)?;
        let param_len = read_be_u32(blob, off + 12)? as usize;
        off += 16;
        if off + param_len > blob.len() {
            return Err(Error::msg("truncated DNG opcode parameter payload"));
        }
        let p = &blob[off..(off + param_len)];
        off += param_len;

        let parsed = match op_id {
            OPCODE_GAIN_MAP if p.len() >= GAIN_MAP_PARAM_LEN => {
                let top = read_be_u32(p, 0)?;
                let left = read_be_u32(p, 4)?;
                let bottom = read_be_u32(p, 8)?;
                let right = read_be_u32(p, 12)?;
                let plane = read_be_u32(p, 16)?;
                let planes = read_be_u32(p, 20)?;
                let row_pitch = read_be_u32(p, 24)?;
                let col_pitch = read_be_u32(p, 28)?;
                let map_points_v = read_be_u32(p, 32)?;
                let map_points_h = read_be_u32(p, 36)?;
                let map_spacing_v = read_be_f64(p, 40)?;
                let map_spacing_h = read_be_f64(p, 48)?;
                let map_origin_v = read_be_f64(p, 56)?;
                let map_origin_h = read_be_f64(p, 64)?;
                let map_planes = read_be_u32(p, 72)?;
                let declared = (map_points_v as usize)
                    .saturating_mul(map_points_h as usize)
                    .saturating_mul(map_planes as usize);
                // Bound the allocation by the bytes actually present: a declared grid that
                // does not fit the payload is malformed and the opcode is skipped (Unknown).
                match gain_map_len(declared, p.len()) {
                    Some(n_vals) => {
                        let mut gains = Vec::with_capacity(n_vals);
                        let mut goff = GAIN_MAP_PARAM_LEN;
                        for _ in 0..n_vals {
                            gains.push(read_be_f32(p, goff)?);
                            goff += 4;
                        }
                        Some(DngOpcode::GainMap(GainMapOpcode {
                            top,
                            left,
                            bottom,
                            right,
                            plane,
                            planes,
                            row_pitch,
                            col_pitch,
                            map_points_v,
                            map_points_h,
                            map_spacing_v,
                            map_spacing_h,
                            map_origin_v,
                            map_origin_h,
                            map_planes,
                            gains,
                        }))
                    }
                    None => None,
                }
            }
            OPCODE_FIX_VIGNETTE_RADIAL if p.len() >= 56 => {
                Some(DngOpcode::FixVignetteRadial(FixVignetteRadialOpcode {
                    k: [
                        read_be_f64(p, 0)?,
                        read_be_f64(p, 8)?,
                        read_be_f64(p, 16)?,
                        read_be_f64(p, 24)?,
                        read_be_f64(p, 32)?,
                    ],
                    cx_hat: read_be_f64(p, 40)?,
                    cy_hat: read_be_f64(p, 48)?,
                }))
            }
            OPCODE_WARP_RECTILINEAR if p.len() >= 20 => {
                let num_planes = read_be_u32(p, 0)? as usize;
                let expected = 4 + num_planes * 48 + 16;
                if p.len() >= expected {
                    let mut planes = Vec::with_capacity(num_planes);
                    let mut poff = 4usize;
                    for _ in 0..num_planes {
                        planes.push(WarpPlaneCoeffs {
                            k: [
                                read_be_f64(p, poff)?,
                                read_be_f64(p, poff + 8)?,
                                read_be_f64(p, poff + 16)?,
                                read_be_f64(p, poff + 24)?,
                            ],
                            m: [read_be_f64(p, poff + 32)?, read_be_f64(p, poff + 40)?],
                        });
                        poff += 48;
                    }
                    let cx_hat = read_be_f64(p, poff)?;
                    let cy_hat = read_be_f64(p, poff + 8)?;
                    Some(DngOpcode::WarpRectilinear(WarpRectilinearOpcode {
                        planes,
                        cx_hat,
                        cy_hat,
                    }))
                } else {
                    None
                }
            }
            _ => None,
        };
        out.push(parsed.unwrap_or_else(|| DngOpcode::Unknown {
            opcode_id: op_id,
            dng_version,
            flags,
            parameters: p.to_vec(),
        }));
    }
    Ok(out)
}

/// Parse a binary TIFF/DNG 1.7 file buffer, returning both optical calibration metadata and
/// physical strip/tile pixel layout. Walks chained IFDs and `SubIFD`s (Tag 330) to bypass
/// low-resolution `IFD0` thumbnails.
pub fn parse_dng_with_layout(buf: &[u8]) -> Result<(DngMetadata, DngPixelLayout)> {
    let (meta, layout, _) = parse_dng_document(buf)?;
    Ok((meta, layout))
}

/// Parse a DNG while also returning the three opcode lists in source order.
pub fn parse_dng_with_opcodes(buf: &[u8]) -> Result<(DngMetadata, DngPixelLayout, DngOpcodeLists)> {
    parse_dng_document(buf)
}

fn parse_dng_document(buf: &[u8]) -> Result<(DngMetadata, DngPixelLayout, DngOpcodeLists)> {
    if buf.len() < 8 {
        return Err(Error::msg("DNG buffer too short (< 8 bytes)"));
    }
    let le = match &buf[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err(Error::msg("invalid TIFF/DNG byte-order header")),
    };
    let magic = read_u16(buf, 2, le)?;
    if magic != 42 {
        return Err(Error::msg(format!(
            "unexpected TIFF magic {magic} (expected 42)"
        )));
    }
    let ifd0_off = read_u32(buf, 4, le)? as usize;
    let (ifd0, mut next_ifd) = parse_ifd_with_next(buf, ifd0_off, le)?;

    let mut dng_version = [0, 0, 0, 0];
    let mut preview_w = 0u32;
    let mut preview_h = 0u32;
    let mut candidate_ifds: Vec<(Vec<TiffEntry>, bool)> = Vec::new();
    let mut visited_offsets = vec![ifd0_off];

    let collect_subifds = |entries: &[TiffEntry], out_offsets: &mut Vec<usize>| {
        for e in entries {
            if e.tag == TAG_SUB_IFDS
                && let Ok(offs) = entry_u32_vec(buf, e, le)
            {
                for o in offs {
                    let ou = o as usize;
                    if ou > 0 && ou < buf.len() && !out_offsets.contains(&ou) {
                        out_offsets.push(ou);
                    }
                }
            }
        }
    };

    for e in &ifd0 {
        match e.tag {
            TAG_DNG_VERSION => dng_version = e.raw_value_bytes,
            TAG_IMAGE_WIDTH => preview_w = entry_scalar_u32(buf, e, le)?,
            TAG_IMAGE_LENGTH => preview_h = entry_scalar_u32(buf, e, le)?,
            _ => {}
        }
    }

    // EXIF SubIFD (tag 34665 in IFD0) carries the focal metadata used for camera intrinsics.
    // The same walk serves JPEG APP1 / PNG eXIf blobs through `parse_exif_intrinsics_at`; a
    // DNG's TIFF header sits at offset 0. Errors keep the pre-existing behaviour: the tags are
    // simply absent and the caller falls back to its own heuristic.
    let exif = parse_exif_intrinsics_at(buf, 0).unwrap_or_default();
    let focal_length_mm = exif.focal_length_mm;
    let focal_length_35mm = exif.focal_length_35mm;
    let focal_plane_x_resolution = exif.focal_plane_x_resolution;
    let focal_plane_y_resolution = exif.focal_plane_y_resolution;
    let focal_plane_resolution_unit = exif.focal_plane_resolution_unit;

    let mut subifd_offsets = Vec::new();
    collect_subifds(&ifd0, &mut subifd_offsets);

    // Walk chained top-level IFDs (some real cameras store full RAW in IFD1 rather than SubIFD).
    let mut chain_steps = 0usize;
    while next_ifd != 0 && next_ifd < buf.len() && chain_steps < 16 {
        chain_steps += 1;
        if visited_offsets.contains(&next_ifd) {
            break;
        }
        visited_offsets.push(next_ifd);
        match parse_ifd_with_next(buf, next_ifd, le) {
            Ok((chained, nxt)) => {
                collect_subifds(&chained, &mut subifd_offsets);
                candidate_ifds.push((chained, true));
                next_ifd = nxt;
            }
            Err(_) => break,
        }
    }

    for off in subifd_offsets {
        if visited_offsets.contains(&off) {
            continue;
        }
        visited_offsets.push(off);
        if let Ok((sub, _)) = parse_ifd_with_next(buf, off, le) {
            candidate_ifds.push((sub, true));
        }
    }

    // Select the highest-resolution full RAW IFD (preferring full-res CFA/LinearRaw over preview).
    let score_ifd = |entries: &[TiffEntry]| -> (u8, u64) {
        let mut w = 0u32;
        let mut h = 0u32;
        let mut phot = 0u16;
        let mut subfile = 0u32;
        for e in entries {
            match e.tag {
                TAG_IMAGE_WIDTH => w = entry_scalar_u32(buf, e, le).unwrap_or(0),
                TAG_IMAGE_LENGTH => h = entry_scalar_u32(buf, e, le).unwrap_or(0),
                TAG_PHOTOMETRIC => phot = entry_scalar_u32(buf, e, le).unwrap_or(0) as u16,
                TAG_NEW_SUBFILE_TYPE => subfile = entry_scalar_u32(buf, e, le).unwrap_or(0),
                _ => {}
            }
        }
        let is_raw = matches!(phot, PHOTOMETRIC_CFA | PHOTOMETRIC_LINEAR_RAW);
        let is_thumb = (subfile & 1) != 0;
        let prio = if is_raw && !is_thumb {
            3
        } else if !is_thumb {
            2
        } else if is_raw {
            1
        } else {
            0
        };
        (prio, (w as u64) * (h as u64))
    };

    let mut chosen = ifd0.clone();
    let mut subifd_routed = false;
    let mut best_score = score_ifd(&ifd0);
    for (cand, is_sub) in candidate_ifds {
        let sc = score_ifd(&cand);
        if sc.1 > 0 && (sc.0 > best_score.0 || (sc.0 == best_score.0 && sc.1 > best_score.1)) {
            best_score = sc;
            chosen = cand;
            subifd_routed = is_sub;
        }
    }

    let mut opcode_lists = DngOpcodeLists::default();

    let mut meta = DngMetadata {
        dng_version,
        preview_width: preview_w,
        preview_height: preview_h,
        main_width: preview_w,
        main_height: preview_h,
        bits_per_sample: 16,
        compression: COMPRESSION_UNCOMPRESSED,
        photometric: PHOTOMETRIC_CFA,
        new_subfile_type: 0,
        subifd_routed,
        cfa_pattern: None,
        black_level: 0.0,
        white_level: 65535.0,
        gain_maps: Vec::new(),
        vignette: None,
        warp_rectilinear: None,
        focal_length_mm,
        focal_length_35mm,
        focal_plane_x_resolution,
        focal_plane_y_resolution,
        focal_plane_resolution_unit,
    };

    let mut layout = DngPixelLayout {
        little_endian: le,
        samples_per_pixel: 1,
        bits_per_sample_per_ch: vec![16],
        sample_format: 1,
        sample_formats: vec![1],
        black_level_repeat: (1, 1),
        black_levels: vec![0.0],
        black_level_delta_h: Vec::new(),
        black_level_delta_v: Vec::new(),
        white_levels: vec![65535.0],
        white_level_tagged: false,
        rows_per_strip: 0,
        strip_offsets: Vec::new(),
        strip_byte_counts: Vec::new(),
        tile_width: 0,
        tile_length: 0,
        tile_offsets: Vec::new(),
        tile_byte_counts: Vec::new(),
        active_area: None,
        default_crop_origin: None,
        default_crop_size: None,
        row_interleave_factor: 1,
        column_interleave_factor: 1,
    };

    // Opcode lists are kept separate and in source order. Inspect both IFD0 and the chosen
    // SubIFD (some writers put calibration opcodes on IFD0), deduplicating identical blobs.
    let op_entries: Vec<&TiffEntry> = if subifd_routed {
        ifd0.iter().chain(chosen.iter()).collect()
    } else {
        chosen.iter().collect()
    };
    let mut seen_opcode_blobs: Vec<(u16, u32, u32)> = Vec::new();
    for e in op_entries {
        if !matches!(
            e.tag,
            TAG_OPCODE_LIST_1 | TAG_OPCODE_LIST_2 | TAG_OPCODE_LIST_3
        ) {
            continue;
        }
        let key = (e.tag, e.value_offset, e.count);
        if seen_opcode_blobs.contains(&key) {
            continue;
        }
        seen_opcode_blobs.push(key);
        let Ok(blob) = entry_bytes(buf, e) else {
            continue;
        };
        let parsed = parse_opcode_list(blob)?;
        match e.tag {
            TAG_OPCODE_LIST_1 => opcode_lists.list1.extend(parsed),
            TAG_OPCODE_LIST_2 => opcode_lists.list2.extend(parsed),
            TAG_OPCODE_LIST_3 => opcode_lists.list3.extend(parsed),
            _ => unreachable!(),
        }
    }

    // Legacy aggregate views retained for the existing API and the BA warp prior. The decoder
    // itself always uses `opcode_lists` so multiple opcodes of the same type compose in order.
    for op in opcode_lists.all() {
        match op {
            DngOpcode::GainMap(g) => meta.gain_maps.push(g.clone()),
            DngOpcode::FixVignetteRadial(v) => meta.vignette = Some(*v),
            DngOpcode::WarpRectilinear(w) => meta.warp_rectilinear = Some(w.clone()),
            DngOpcode::Unknown { .. } => {}
        }
    }

    for e in &chosen {
        match e.tag {
            TAG_NEW_SUBFILE_TYPE => meta.new_subfile_type = entry_scalar_u32(buf, e, le)?,
            TAG_IMAGE_WIDTH => meta.main_width = entry_scalar_u32(buf, e, le)?,
            TAG_IMAGE_LENGTH => meta.main_height = entry_scalar_u32(buf, e, le)?,
            TAG_BITS_PER_SAMPLE => {
                let vals = entry_u32_vec(buf, e, le)?;
                if let Some(&first) = vals.first() {
                    meta.bits_per_sample = first as u16;
                }
                if !vals.is_empty() {
                    layout.bits_per_sample_per_ch = vals.into_iter().map(|v| v as u16).collect();
                }
            }
            TAG_SAMPLES_PER_PIXEL => {
                layout.samples_per_pixel = entry_scalar_u32(buf, e, le)?.max(1) as u16;
            }
            TAG_SAMPLE_FORMAT => {
                let vals = entry_u32_vec(buf, e, le)?;
                if let Some(&first) = vals.first() {
                    layout.sample_format = first as u16;
                }
                if !vals.is_empty() {
                    layout.sample_formats = vals.into_iter().map(|v| v as u16).collect();
                }
            }
            TAG_COMPRESSION => meta.compression = entry_scalar_u32(buf, e, le)? as u16,
            TAG_PHOTOMETRIC => meta.photometric = entry_scalar_u32(buf, e, le)? as u16,
            TAG_BLACK_LEVEL_REPEAT_DIM => {
                let vals = entry_u32_vec(buf, e, le)?;
                if vals.len() >= 2 {
                    layout.black_level_repeat = (vals[0].max(1), vals[1].max(1));
                }
            }
            TAG_BLACK_LEVEL_DELTA_H => {
                layout.black_level_delta_h = entry_f64_vec(buf, e, le)?;
            }
            TAG_BLACK_LEVEL_DELTA_V => {
                layout.black_level_delta_v = entry_f64_vec(buf, e, le)?;
            }
            TAG_BLACK_LEVEL => {
                let vals = entry_f64_vec(buf, e, le)?;
                if !vals.is_empty() {
                    meta.black_level = vals.iter().sum::<f64>() / (vals.len() as f64);
                    layout.black_levels = vals;
                }
            }
            TAG_WHITE_LEVEL => {
                let vals = entry_f64_vec(buf, e, le)?;
                if !vals.is_empty() {
                    meta.white_level = vals.iter().sum::<f64>() / (vals.len() as f64);
                    layout.white_levels = vals;
                    layout.white_level_tagged = true;
                }
            }
            TAG_CFA_PATTERN => {
                let b = entry_bytes(buf, e)?;
                if b.len() >= 4 {
                    meta.cfa_pattern = Some(CfaPattern::from_bytes([b[0], b[1], b[2], b[3]]));
                }
            }
            TAG_STRIP_OFFSETS => layout.strip_offsets = entry_u32_vec(buf, e, le)?,
            TAG_ROWS_PER_STRIP => layout.rows_per_strip = entry_scalar_u32(buf, e, le)?,
            TAG_STRIP_BYTE_COUNTS => layout.strip_byte_counts = entry_u32_vec(buf, e, le)?,
            TAG_TILE_WIDTH => layout.tile_width = entry_scalar_u32(buf, e, le)?,
            TAG_TILE_LENGTH => layout.tile_length = entry_scalar_u32(buf, e, le)?,
            TAG_TILE_OFFSETS => layout.tile_offsets = entry_u32_vec(buf, e, le)?,
            TAG_TILE_BYTE_COUNTS => layout.tile_byte_counts = entry_u32_vec(buf, e, le)?,
            TAG_ACTIVE_AREA => {
                let vals = entry_u32_vec(buf, e, le)?;
                if vals.len() >= 4 {
                    layout.active_area = Some([vals[0], vals[1], vals[2], vals[3]]);
                }
            }
            TAG_DEFAULT_CROP_ORIGIN => {
                let vals = entry_f64_vec(buf, e, le)?;
                if vals.len() >= 2 {
                    layout.default_crop_origin = Some([vals[0], vals[1]]);
                }
            }
            TAG_DEFAULT_CROP_SIZE => {
                let vals = entry_f64_vec(buf, e, le)?;
                if vals.len() >= 2 {
                    layout.default_crop_size = Some([vals[0], vals[1]]);
                }
            }
            TAG_ROW_INTERLEAVE_FACTOR => {
                layout.row_interleave_factor = entry_scalar_u32(buf, e, le)?.max(1);
            }
            TAG_COLUMN_INTERLEAVE_FACTOR => {
                layout.column_interleave_factor = entry_scalar_u32(buf, e, le)?.max(1);
            }
            _ => {}
        }
    }

    if layout.rows_per_strip == 0 {
        layout.rows_per_strip = meta.main_height;
    }

    Ok((meta, layout, opcode_lists))
}

/// Parse a binary TIFF/DNG 1.7 file buffer, bypassing the IFD0 preview thumbnail trap to
/// select the high-resolution `SubIFD` payload and extracting all `OpcodeList2/3` polynomials.
pub fn parse_dng_bytes(buf: &[u8]) -> Result<DngMetadata> {
    parse_dng_with_layout(buf).map(|(m, _)| m)
}

/// Parse a DNG 1.7 file from disk (including stealing `OpcodeList3` from `reference_lens56_opcodes.dng`).
pub fn parse_dng_file(path: &Path) -> Result<DngMetadata> {
    let bytes = fs::read(path)
        .map_err(|e| Error::msg(format!("cannot read DNG `{}`: {e}", path.display())))?;
    parse_dng_bytes(&bytes)
}

// ============================================================================
// 2b. Native DNG Pixel Decoding (Uncompressed Strips/Tiles & ITU-T T.81 SOF3 Lossless JPEG)
// ============================================================================

#[derive(Default, Clone)]
struct LjpegHuffTable {
    /// For each bit-length `1..=16`, the inclusive `max_code` and the `val_ptr` offset into
    /// `values` (canonical JPEG code assignment).
    min_code: [i32; 17],
    max_code: [i32; 17],
    val_ptr: [usize; 17],
    values: Vec<u8>,
    valid: bool,
}

impl LjpegHuffTable {
    fn from_counts(counts: &[u8; 16], values: Vec<u8>) -> Self {
        let mut t = Self {
            min_code: [0; 17],
            max_code: [-1; 17],
            val_ptr: [0; 17],
            values,
            valid: true,
        };
        let mut code = 0i32;
        let mut idx = 0usize;
        for bits in 1..=16 {
            let n = counts[bits - 1] as usize;
            if n > 0 {
                t.val_ptr[bits] = idx;
                t.min_code[bits] = code;
                t.max_code[bits] = code + (n as i32) - 1;
                code += n as i32;
                idx += n;
            }
            code <<= 1;
        }
        t
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn refill(&mut self, need: u32) -> Result<()> {
        while self.bit_cnt < need {
            if self.pos >= self.data.len() {
                // Pad trailing bits with zeros at end of scan per JPEG spec.
                self.bit_buf <<= 8;
                self.bit_cnt += 8;
                continue;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF && self.pos < self.data.len() {
                let next = self.data[self.pos];
                if next == 0x00 {
                    // Stuffed literal 0xFF byte.
                    self.pos += 1;
                } else if (0xD0..=0xD7).contains(&next) {
                    // Restart marker encountered inside scan: skip it cleanly.
                    self.pos += 1;
                    continue;
                } else {
                    // Other marker (e.g. EOI): rewind so marker parser sees it, pad 0.
                    self.pos -= 1;
                    self.bit_buf <<= 8;
                    self.bit_cnt += 8;
                    continue;
                }
            }
            self.bit_buf = (self.bit_buf << 8) | (b as u64);
            self.bit_cnt += 8;
        }
        Ok(())
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.refill(n)?;
        self.bit_cnt -= n;
        let mask = (1u64 << n) - 1;
        Ok(((self.bit_buf >> self.bit_cnt) & mask) as u32)
    }

    fn decode_huff(&mut self, table: &LjpegHuffTable) -> Result<u8> {
        if !table.valid {
            return Err(Error::msg(
                "Lossless JPEG referenced undefined Huffman table",
            ));
        }
        let mut code = 0i32;
        for bits in 1..=16 {
            code = (code << 1) | (self.read_bits(1)? as i32);
            if table.max_code[bits] >= 0 && code <= table.max_code[bits] {
                let idx = table.val_ptr[bits] + (code - table.min_code[bits]) as usize;
                return table
                    .values
                    .get(idx)
                    .copied()
                    .ok_or_else(|| Error::msg("Lossless JPEG Huffman index out of range"));
            }
        }
        Err(Error::msg("Lossless JPEG invalid Huffman codeword"))
    }

    fn decode_diff(&mut self, table: &LjpegHuffTable) -> Result<i32> {
        let ssss = self.decode_huff(table)? as u32;
        if ssss == 0 {
            return Ok(0);
        }
        if ssss == 16 {
            return Ok(-32768);
        }
        if ssss > 16 {
            return Err(Error::msg(format!(
                "Lossless JPEG invalid category ssss={ssss}"
            )));
        }
        let bits = self.read_bits(ssss)? as i32;
        let half = 1i32 << (ssss - 1);
        if bits < half {
            Ok(bits - ((1i32 << ssss) - 1))
        } else {
            Ok(bits)
        }
    }

    fn align_and_skip_rst(&mut self) {
        self.bit_cnt = 0;
        self.bit_buf = 0;
        while self.pos + 1 < self.data.len() && self.data[self.pos] == 0xFF {
            let m = self.data[self.pos + 1];
            if m == 0xFF {
                self.pos += 1;
            } else if (0xD0..=0xD7).contains(&m) {
                self.pos += 2;
                break;
            } else {
                break;
            }
        }
    }
}

/// Sound bound on the samples a payload can possibly carry before any allocation.
///
/// Uncompressed and Lossless-JPEG data spend at least one bit per sample (an 8-bit
/// uncompressed sample is the cheapest at exactly one byte, packed 10/12/14-bit samples are
/// still more than one bit each), so a payload of `payload_bytes` cannot encode more than
/// `8 * payload_bytes` samples. A truncated or corrupt header that declares a giant grid is
/// refused from this bound instead of aborting on the allocation. JPEG-XL is exempt: a flat
/// frame compresses far below one bit per sample, so no such lower bound exists.
fn declared_samples_fit_payload(compression: u16, declared: usize, payload_bytes: usize) -> bool {
    if unbounded_alloc_sabotage() {
        return true;
    }
    if compression == COMPRESSION_JPEG_XL {
        return true;
    }
    declared <= payload_bytes.saturating_mul(8)
}

/// Decode an ITU-T T.81 SOF3 Lossless JPEG stream (used by Android/Samsung/Adobe DNG
/// `Compression = 7` strips & tiles) into `(width, height, num_components, interleaved_u16)`.
pub fn decode_lossless_jpeg_sof3(stream: &[u8]) -> Result<(usize, usize, usize, Vec<u16>)> {
    if stream.len() < 4 || stream[0] != 0xFF || stream[1] != 0xD8 {
        return Err(Error::msg("Lossless JPEG missing SOI (0xFFD8) marker"));
    }
    let mut pos = 2usize;
    let mut tables = vec![LjpegHuffTable::default(); 4];
    let mut precision = 0u8;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut n_comp = 0usize;
    let mut comp_ids = Vec::new();
    let mut restart_interval = 0usize;

    while pos + 1 < stream.len() {
        while pos < stream.len() && stream[pos] != 0xFF {
            pos += 1;
        }
        while pos < stream.len() && stream[pos] == 0xFF {
            pos += 1;
        }
        if pos >= stream.len() {
            break;
        }
        let marker = stream[pos];
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > stream.len() {
            return Err(Error::msg("truncated Lossless JPEG marker length"));
        }
        let seg_len = u16::from_be_bytes([stream[pos], stream[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > stream.len() {
            return Err(Error::msg("invalid Lossless JPEG segment length"));
        }
        let seg = &stream[(pos + 2)..(pos + seg_len)];
        pos += seg_len;

        match marker {
            0xC4 => {
                // DHT (Define Huffman Table)
                let mut sp = 0usize;
                while sp < seg.len() {
                    if sp + 17 > seg.len() {
                        return Err(Error::msg("truncated Lossless JPEG DHT segment"));
                    }
                    let tc_th = seg[sp];
                    let th = (tc_th & 0x0F) as usize;
                    sp += 1;
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[sp..sp + 16]);
                    sp += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if sp + total > seg.len() {
                        return Err(Error::msg("truncated Lossless JPEG DHT symbols"));
                    }
                    let vals = seg[sp..sp + total].to_vec();
                    sp += total;
                    if th < 4 {
                        tables[th] = LjpegHuffTable::from_counts(&counts, vals);
                    }
                }
            }
            0xC3 => {
                // SOF3 (Lossless Huffman)
                if seg.len() < 6 {
                    return Err(Error::msg("truncated SOF3 header"));
                }
                precision = seg[0];
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                n_comp = seg[5] as usize;
                if !(2..=16).contains(&precision) || n_comp == 0 || n_comp > 4 {
                    return Err(Error::msg(format!(
                        "unsupported SOF3 precision={precision} comps={n_comp}"
                    )));
                }
                if seg.len() < 6 + n_comp * 3 {
                    return Err(Error::msg("truncated SOF3 component spec"));
                }
                comp_ids.clear();
                for c in 0..n_comp {
                    comp_ids.push(seg[6 + c * 3]);
                }
            }
            0xDD => {
                // DRI (Define Restart Interval)
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xDA => {
                // SOS (Start of Scan)
                // `precision` is only ever set by a SOF3 segment, so it distinguishes a scan
                // that truly arrived without a frame header from a frame header that declared
                // an empty image (a zero dimension is refused here: it can decode no samples,
                // and calling it "before SOF3" would misreport where the stream broke).
                if precision == 0 {
                    return Err(Error::msg("Lossless JPEG SOS encountered before SOF3"));
                }
                if width == 0 || height == 0 {
                    return Err(Error::msg(format!(
                        "Lossless JPEG SOF3 declares an empty image (width={width}, height={height})"
                    )));
                }
                if seg.len() < 1 + n_comp * 2 + 3 {
                    return Err(Error::msg("truncated Lossless JPEG SOS header"));
                }
                let ns = seg[0] as usize;
                if ns != n_comp {
                    return Err(Error::msg("Lossless JPEG non-interleaved scan unsupported"));
                }
                let mut td = vec![0usize; ns];
                for c in 0..ns {
                    td[c] = ((seg[1 + c * 2 + 1] >> 4) & 0x0F) as usize;
                    if td[c] >= 4 {
                        return Err(Error::msg("Lossless JPEG table index out of range"));
                    }
                }
                let predictor = seg[1 + ns * 2];
                // ITU-T T.81 Annex H defines predictors 1..=7 for lossless; 0 and 8..=15 are
                // reserved. Decoding a reserved value as predictor 1 would silently reinterpret
                // the differential samples exactly like the component-layout hole above.
                if !(1..=7).contains(&predictor) {
                    return Err(Error::msg(format!(
                        "unsupported Lossless JPEG predictor {predictor} (T.81 allows 1..=7)"
                    )));
                }
                let al = (seg[1 + ns * 2 + 2] & 0x0F) as u32;
                let init_pred = 1i32 << ((precision as u32).saturating_sub(al).saturating_sub(1));

                // Every sample costs at least one Huffman bit, so a corrupt SOF3 that declares
                // a giant frame in a tiny stream is refused before the output allocation.
                let declared = width
                    .checked_mul(height)
                    .and_then(|n| n.checked_mul(n_comp))
                    .ok_or_else(|| Error::msg("Lossless JPEG sample count overflows usize"))?;
                let scan_bytes = stream.len() - pos;
                if !declared_samples_fit_payload(COMPRESSION_LOSSLESS_JPEG, declared, scan_bytes) {
                    return Err(Error::msg(format!(
                        "Lossless JPEG declares {declared} samples but the scan carries only \
                         {scan_bytes} bytes (at least one bit per sample is required)"
                    )));
                }
                let mut out = vec![0u16; declared];
                let mut reader = JpegBitReader::new(stream, pos);
                let mut mcu_in_interval = 0usize;
                let mut interval_row_start = 0usize;

                for y in 0..height {
                    for x in 0..width {
                        if restart_interval > 0 && mcu_in_interval == restart_interval {
                            reader.align_and_skip_rst();
                            mcu_in_interval = 0;
                            interval_row_start = y;
                        }
                        let is_first_in_interval =
                            restart_interval > 0 && mcu_in_interval == 0 && y == interval_row_start;
                        for c in 0..n_comp {
                            let pred = if (x == 0 && y == 0) || is_first_in_interval {
                                init_pred
                            } else if y == 0
                                || (restart_interval > 0
                                    && y == interval_row_start
                                    && x > 0
                                    && mcu_in_interval < width)
                            {
                                out[(y * width + (x - 1)) * n_comp + c] as i32
                            } else if x == 0 {
                                out[((y - 1) * width) * n_comp + c] as i32
                            } else {
                                let ra = out[(y * width + (x - 1)) * n_comp + c] as i32;
                                let rb = out[((y - 1) * width + x) * n_comp + c] as i32;
                                let rc = out[((y - 1) * width + (x - 1)) * n_comp + c] as i32;
                                match predictor {
                                    1 => ra,
                                    2 => rb,
                                    3 => rc,
                                    4 => ra + rb - rc,
                                    5 => ra + ((rb - rc) >> 1),
                                    6 => rb + ((ra - rc) >> 1),
                                    7 => (ra + rb) >> 1,
                                    _ => ra,
                                }
                            };
                            let diff = reader.decode_diff(&tables[td[c]])?;
                            let val = (pred.wrapping_add(diff) & 0xFFFF) as u16;
                            out[(y * width + x) * n_comp + c] = val;
                        }
                        mcu_in_interval += 1;
                    }
                }
                if al > 0 {
                    for v in &mut out {
                        *v = v.wrapping_shl(al);
                    }
                }
                return Ok((width, height, n_comp, out));
            }
            _ => {}
        }
    }
    Err(Error::msg("Lossless JPEG stream missing SOS scan data"))
}

/// Encode an interleaved `u16` pixel block into ITU-T T.81 SOF3 Lossless JPEG (predictor 1,
/// standard DC Huffman table) for generating realistic Lossless-JPEG DNG test fixtures.
pub fn encode_lossless_jpeg_sof3(
    samples: &[u16],
    width: usize,
    height: usize,
    n_comp: usize,
    precision: u8,
) -> Vec<u8> {
    assert_eq!(samples.len(), width * height * n_comp);
    assert!((8..=16).contains(&precision));
    assert!((1..=4).contains(&n_comp));

    // Simple complete prefix-free Huffman table covering categories ssss = 0..=16:
    // 1 code of len 2 (00 -> ssss=0), 15 codes of len 5 (01000..10110 -> ssss=1..15),
    // 1 code of len 6 (101110 -> ssss=16).
    let mut counts = [0u8; 16];
    counts[1] = 1; // len 2 -> 1 symbol (0)
    counts[4] = 15; // len 5 -> 15 symbols (1..=15)
    counts[5] = 1; // len 6 -> 1 symbol (16)
    let values: Vec<u8> = (0u8..=16).collect();
    // Build canonical codes from (counts, values)
    let mut sym_code = [(0u32, 0u32); 17]; // (code, len)
    let mut code = 0u32;
    let mut idx = 0usize;
    for bits in 1..=16u32 {
        let n = counts[(bits - 1) as usize] as usize;
        for _ in 0..n {
            let s = values[idx] as usize;
            sym_code[s] = (code, bits);
            code += 1;
            idx += 1;
        }
        code <<= 1;
    }

    let mut out = Vec::new();
    // SOI
    out.extend_from_slice(&[0xFF, 0xD8]);
    // DHT (table 0)
    out.extend_from_slice(&[0xFF, 0xC4]);
    let dht_len = (2 + 1 + 16 + values.len()) as u16;
    out.extend_from_slice(&dht_len.to_be_bytes());
    out.push(0x00);
    out.extend_from_slice(&counts);
    out.extend_from_slice(&values);
    // SOF3
    out.extend_from_slice(&[0xFF, 0xC3]);
    let sof_len = (8 + 3 * n_comp) as u16;
    out.extend_from_slice(&sof_len.to_be_bytes());
    out.push(precision);
    out.extend_from_slice(&(height as u16).to_be_bytes());
    out.extend_from_slice(&(width as u16).to_be_bytes());
    out.push(n_comp as u8);
    for c in 0..n_comp {
        out.push((c + 1) as u8);
        out.push(0x11);
        out.push(0);
    }
    // SOS (predictor = 1, Al = 0)
    out.extend_from_slice(&[0xFF, 0xDA]);
    let sos_len = (6 + 2 * n_comp) as u16;
    out.extend_from_slice(&sos_len.to_be_bytes());
    out.push(n_comp as u8);
    for c in 0..n_comp {
        out.push((c + 1) as u8);
        out.push(0x00); // table 0
    }
    out.push(1); // Ss = predictor 1
    out.push(0); // Se = 0
    out.push(0); // Ah/Al = 0

    let mut bit_buf = 0u64;
    let mut bit_cnt = 0u32;
    fn emit_bits(val: u32, n: u32, dst: &mut Vec<u8>, bit_buf: &mut u64, bit_cnt: &mut u32) {
        if n == 0 {
            return;
        }
        *bit_buf = (*bit_buf << n) | ((val as u64) & ((1u64 << n) - 1));
        *bit_cnt += n;
        while *bit_cnt >= 8 {
            *bit_cnt -= 8;
            let byte = ((*bit_buf >> *bit_cnt) & 0xFF) as u8;
            dst.push(byte);
            if byte == 0xFF {
                dst.push(0x00);
            }
        }
    }

    let init_pred = 1i32 << ((precision as u32) - 1);
    for y in 0..height {
        for x in 0..width {
            for c in 0..n_comp {
                let cur = samples[(y * width + x) * n_comp + c] as i32;
                let pred = if x == 0 && y == 0 {
                    init_pred
                } else if x == 0 {
                    samples[((y - 1) * width) * n_comp + c] as i32
                } else {
                    samples[(y * width + (x - 1)) * n_comp + c] as i32
                };
                let mut diff = (cur - pred) & 0xFFFF;
                if diff >= 32768 {
                    diff -= 65536;
                }
                if diff == 0 {
                    let (hc, hl) = sym_code[0];
                    emit_bits(hc, hl, &mut out, &mut bit_buf, &mut bit_cnt);
                } else if diff == -32768 {
                    let (hc, hl) = sym_code[16];
                    emit_bits(hc, hl, &mut out, &mut bit_buf, &mut bit_cnt);
                } else {
                    let abs_d = diff.unsigned_abs();
                    let ssss = 32 - abs_d.leading_zeros();
                    let (hc, hl) = sym_code[ssss as usize];
                    emit_bits(hc, hl, &mut out, &mut bit_buf, &mut bit_cnt);
                    let extra = if diff > 0 {
                        diff as u32
                    } else {
                        (diff + ((1i32 << ssss) - 1)) as u32
                    };
                    emit_bits(extra, ssss, &mut out, &mut bit_buf, &mut bit_cnt);
                }
            }
        }
    }
    if bit_cnt > 0 {
        let pad = 8 - bit_cnt;
        emit_bits((1u32 << pad) - 1, pad, &mut out, &mut bit_buf, &mut bit_cnt);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    out
}

fn unpack_uncompressed_block(raw: &[u8], count: usize, bps: u16, le: bool) -> Result<Vec<u16>> {
    // Validate the payload length before allocating the declared sample grid: a truncated
    // block that declares a huge count must not allocate it first.
    let need_bytes = match bps {
        8 => Some(count),
        16 => count.checked_mul(2),
        10 | 12 | 14 => count.checked_mul(bps as usize).map(|bits| bits.div_ceil(8)),
        _ => None,
    };
    let Some(need_bytes) = need_bytes else {
        return Err(Error::msg(format!(
            "unsupported uncompressed DNG BitsPerSample={bps}"
        )));
    };
    if raw.len() < need_bytes {
        return Err(Error::msg(format!(
            "truncated {bps}-bit uncompressed DNG block: {} bytes for {count} samples, \
             {need_bytes} required",
            raw.len()
        )));
    }
    let mut out = vec![0u16; count];
    match bps {
        8 => {
            for i in 0..count {
                out[i] = raw[i] as u16;
            }
        }
        16 => {
            for i in 0..count {
                let b = [raw[i * 2], raw[i * 2 + 1]];
                out[i] = if le {
                    u16::from_le_bytes(b)
                } else {
                    u16::from_be_bytes(b)
                };
            }
        }
        10 | 12 | 14 => {
            // Packed MSB-first bitstream (standard TIFF/DNG packed raw). `need_bytes` above
            // covers every sample, so the byte pulls below stay in bounds.
            let bpp = bps as usize;
            let mask = (1u32 << bpp) - 1;
            let mut bit_buf = 0u64;
            let mut bit_cnt = 0usize;
            let mut pos = 0usize;
            for dst in &mut out {
                while bit_cnt < bpp {
                    bit_buf = (bit_buf << 8) | (raw[pos] as u64);
                    bit_cnt += 8;
                    pos += 1;
                }
                bit_cnt -= bpp;
                *dst = ((bit_buf >> bit_cnt) as u32 & mask) as u16;
            }
        }
        _ => unreachable!("BitsPerSample was validated above"),
    }
    Ok(out)
}

/// Convert a TIFF Technical Note 3 / OpenEXR HALF (IEEE 754 binary16) bit pattern to `f32`.
fn half_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as f32;
    let magnitude = match exp {
        0 => mant * 2f32.powi(-24),
        0x1F => {
            if mant == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + mant / 1024.0) * 2f32.powi(exp - 15),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// Convert a TIFF Technical Note 3 24-bit float (1 sign, 7 exponent bits biased by 64,
/// 16 mantissa bits) to `f32`.
fn float24_to_f32(bits: u32) -> f32 {
    let sign = (bits >> 23) & 1;
    let exp = ((bits >> 16) & 0x7F) as i32;
    let mant = (bits & 0xFFFF) as f32;
    let magnitude = match exp {
        0 => mant * 2f32.powi(-79),
        0x7F => {
            if mant == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + mant / 65536.0) * 2f32.powi(exp - 64),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// Unpack uncompressed `SampleFormat = 3` (IEEE floating point) samples. `BitsPerSample` may be
/// 16 (HALF), 24 (TIFF Technical Note 3) or 32 (binary32); 16- and 32-bit samples use the file
/// byte order, while 24-bit samples are packed MSB-first regardless of file endianness.
fn unpack_uncompressed_float_block(
    raw: &[u8],
    count: usize,
    bps: u16,
    le: bool,
) -> Result<Vec<f32>> {
    // Validate the payload length before allocating the declared sample grid: a truncated
    // block that declares a huge count must not allocate it first.
    let need_bytes = match bps {
        16 => count.checked_mul(2),
        24 => count.checked_mul(3),
        32 => count.checked_mul(4),
        _ => None,
    };
    let Some(need_bytes) = need_bytes else {
        return Err(Error::msg(format!(
            "unsupported floating-point DNG BitsPerSample={bps} (supported: 16, 24, 32)"
        )));
    };
    if raw.len() < need_bytes {
        return Err(Error::msg(format!(
            "truncated {bps}-bit float uncompressed DNG block: {} bytes for {count} samples, \
             {need_bytes} required",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(count);
    match bps {
        16 => {
            for i in 0..count {
                let b = [raw[i * 2], raw[i * 2 + 1]];
                let bits = if le {
                    u16::from_le_bytes(b)
                } else {
                    u16::from_be_bytes(b)
                };
                out.push(half_to_f32(bits));
            }
        }
        24 => {
            for i in 0..count {
                let bits = ((raw[i * 3] as u32) << 16)
                    | ((raw[i * 3 + 1] as u32) << 8)
                    | (raw[i * 3 + 2] as u32);
                out.push(float24_to_f32(bits));
            }
        }
        32 => {
            for i in 0..count {
                let b = [raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]];
                out.push(f32::from_bits(if le {
                    u32::from_le_bytes(b)
                } else {
                    u32::from_be_bytes(b)
                }));
            }
        }
        _ => unreachable!("BitsPerSample was validated above"),
    }
    Ok(out)
}

/// One decoded strip or tile: its *actual* sample dimensions (which may be smaller than the
/// nominal `TileWidth`/`TileLength` at the right/bottom edge) plus its sample buffer.
struct DecodedBlock {
    width: usize,
    height: usize,
    samples: Vec<f64>,
}

/// Decode a DNG 1.7 JPEG-XL (`Compression = 52546`) strip or tile codestream via `jxl-oxide`.
///
/// The returned block carries the codestream's actual dimensions, not the nominal tile size:
/// DNG edge tiles may be smaller than `TileWidth`/`TileLength`, and de-interleaving plus the
/// caller's copy loop must use the real dimensions (not zero-padded nominal tiles).
fn decode_jpeg_xl_block(
    slice: &[u8],
    bw: usize,
    bh: usize,
    spp: usize,
    bps: u16,
    is_float: bool,
) -> Result<DecodedBlock> {
    let image = jxl_oxide::JxlImage::builder()
        .read(std::io::Cursor::new(slice))
        .map_err(|e| Error::msg(format!("JPEG-XL DNG header decode failed: {e}")))?;
    let render = image
        .render_frame(0)
        .map_err(|e| Error::msg(format!("JPEG-XL DNG frame render failed: {e}")))?;
    let fb = render.image_all_channels();
    let src_w = fb.width();
    let src_h = fb.height();
    let jc = fb.channels();
    let samples = fb.buf();

    if src_w == 0 || src_h == 0 || jc == 0 {
        return Err(Error::msg("JPEG-XL DNG decoded empty frame"));
    }
    // A short codestream must not be expanded by replicating channel 0: that silently
    // reinterprets a grayscale frame as LinearRaw RGB, the same class of hole the Lossless
    // JPEG path refuses by requiring `jc == spp` up front.
    if jc != spp && !jxl_layout_sabotage() {
        return Err(Error::msg(format!(
            "JPEG-XL DNG codestream carries {jc} channels but the DNG block needs {spp}; \
             refusing to replicate channel 0"
        )));
    }
    let jw = src_w.min(bw).max(1);
    let jh = src_h.min(bh).max(1);
    let max_code = ((1u32 << bps.clamp(1, 16)) - 1) as f64;
    let mut out = vec![0.0_f64; jw * jh * spp];
    for y in 0..jh {
        for x in 0..jw {
            for c in 0..spp {
                let sc = c.min(jc - 1);
                let v = f64::from(samples[(y * src_w + x) * jc + sc]);
                out[(y * jw + x) * spp + c] = if is_float {
                    v
                } else {
                    (v.clamp(0.0, 1.0) * max_code).round_ties_even()
                };
            }
        }
    }
    Ok(DecodedBlock {
        width: jw,
        height: jh,
        samples: out,
    })
}

/// Undo DNG 1.7.1 `RowInterleaveFactor` (tag `50975`) and `ColumnInterleaveFactor`
/// (tag `52547`) planar sub-image interleaving on a decoded `(bw x bh x spp)` block.
fn deinterleave_block<T: Copy + Default>(
    src: &[T],
    bw: usize,
    bh: usize,
    spp: usize,
    row_factor: usize,
    col_factor: usize,
) -> Vec<T> {
    let rf = row_factor.max(1);
    let cf = col_factor.max(1);
    if rf == 1 && cf == 1 {
        return src.to_vec();
    }
    // Precompute starting row offset for each row phase `0..rf`, and col offset for `0..cf`.
    let mut row_off = vec![0usize; rf];
    let mut acc = 0usize;
    for (p, off) in row_off.iter_mut().enumerate() {
        *off = acc;
        acc += (bh + rf - 1 - p) / rf;
    }
    let mut col_off = vec![0usize; cf];
    let mut acc_c = 0usize;
    for (p, off) in col_off.iter_mut().enumerate() {
        *off = acc_c;
        acc_c += (bw + cf - 1 - p) / cf;
    }
    let mut dst = vec![T::default(); bw * bh * spp];
    for y in 0..bh {
        let ey = row_off[y % rf] + (y / rf);
        for x in 0..bw {
            let ex = col_off[x % cf] + (x / cf);
            let s_idx = (ey * bw + ex) * spp;
            let d_idx = (y * bw + x) * spp;
            dst[d_idx..d_idx + spp].copy_from_slice(&src[s_idx..s_idx + spp]);
        }
    }
    dst
}

/// Apply one DNG `OpcodeList` to a `width x height x spp` pixel buffer, in file order.
///
/// DNG 1.7.1 Chapter 7: opcodes in a list are applied sequentially, and image values are
/// clipped to the list's logical range after each opcode (`0..2^BitsPerSample-1` for
/// `OpcodeList1`, `0.0..1.0` for `OpcodeList2/3`). `bounds` is the coordinate frame the
/// opcode's relative gain-map placement references.
fn apply_opcode_list(
    list: &[DngOpcode],
    pixels: &mut [f64],
    width: usize,
    height: usize,
    spp: usize,
    bounds: DngImageBounds,
    clip: Option<(f64, f64)>,
) -> Result<()> {
    if list.is_empty() {
        return Ok(());
    }
    let clamp = |v: f64| match clip {
        Some((lo, hi)) => v.clamp(lo, hi),
        None => v,
    };
    for opcode in list {
        match opcode {
            DngOpcode::GainMap(gm) => {
                for y in 0..height {
                    for x in 0..width {
                        for plane in 0..spp {
                            if let Some(gain) = gm.eval_pixel(x as f64, y as f64, plane, &bounds) {
                                let idx = (y * width + x) * spp + plane;
                                pixels[idx] = clamp(pixels[idx] * gain);
                            }
                        }
                    }
                }
            }
            DngOpcode::FixVignetteRadial(vignette) => {
                for y in 0..height {
                    for x in 0..width {
                        let gain =
                            vignette.eval_gain(x as f64, y as f64, width as f64, height as f64);
                        for plane in 0..spp {
                            let idx = (y * width + x) * spp + plane;
                            pixels[idx] = clamp(pixels[idx] * gain);
                        }
                    }
                }
            }
            DngOpcode::WarpRectilinear(_) => {
                // Geometric warps are evaluated analytically against f64 rays by the scan
                // pipeline; the decoder deliberately does not resample pixels (0 resampled
                // pixels), so there is nothing to do here.
            }
            DngOpcode::Unknown {
                opcode_id, flags, ..
            } => {
                if flags & 1 == 0 {
                    return Err(Error::msg(format!(
                        "DNG opcode list contains unsupported non-optional opcode ID {opcode_id}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Decode full linear RGB + luminance pixels directly from a binary DNG file buffer,
/// applying parsed `OpcodeList2` (`GainMap`) and `OpcodeList3` (`FixVignetteRadial`)
/// radiometrically while keeping `WarpRectilinear` strictly analytical (zero pixel warping!).
///
/// Supports:
/// - `Compression = 1` (Uncompressed 8/10/12/14/16-bit, strips or tiles)
/// - `Compression = 7` (Lossless JPEG SOF3 ITU-T T.81, strips or tiles)
/// - `Compression = 52546` (DNG 1.7 JPEG-XL strips or tiles via `jxl-oxide`, including
///   `RowInterleaveFactor` 50975 / `ColumnInterleaveFactor` 52547 de-interleaving)
/// - `Photometric = 32803` (CFA Bayer, demosaiced via Malvar–He–Cutler `f64`) and
///   `Photometric = 34892` (LinearRaw 1-ch gray or 3-ch RGB)
pub fn decode_dng_bytes(buf: &[u8]) -> Result<DecodedDngImage> {
    let (meta, layout, opcodes) = parse_dng_with_opcodes(buf)?;
    if meta.main_width == 0 || meta.main_height == 0 {
        return Err(Error::msg("DNG has zero image dimensions"));
    }
    if meta.compression != COMPRESSION_UNCOMPRESSED
        && meta.compression != COMPRESSION_LOSSLESS_JPEG
        && meta.compression != COMPRESSION_JPEG_XL
    {
        return Err(Error::msg(format!(
            "unsupported DNG compression={} (supported: 1=Uncompressed, 7=Lossless JPEG SOF3, 52546=JPEG-XL)",
            meta.compression
        )));
    }

    let w = meta.main_width as usize;
    let h = meta.main_height as usize;
    let spp = layout.samples_per_pixel.max(1) as usize;
    let row_if = layout.row_interleave_factor.max(1) as usize;
    let col_if = layout.column_interleave_factor.max(1) as usize;
    let sample_formats = if layout.sample_formats.is_empty() {
        vec![layout.sample_format.max(1)]
    } else {
        layout.sample_formats.clone()
    };
    let is_float = sample_formats.iter().all(|&f| f == 3);
    let is_uint = sample_formats.iter().all(|&f| f == 1);
    if !is_float && !is_uint {
        return Err(Error::msg(format!(
            "unsupported DNG SampleFormat set {sample_formats:?} (supported: 1=unsigned integer, 3=IEEE float)"
        )));
    }
    if is_float && !matches!(meta.bits_per_sample, 16 | 24 | 32) {
        return Err(Error::msg(format!(
            "unsupported floating-point DNG BitsPerSample={} (supported: 16, 24, 32)",
            meta.bits_per_sample
        )));
    }
    if !is_float && meta.bits_per_sample > 16 {
        return Err(Error::msg(format!(
            "unsupported integer DNG BitsPerSample={} (supported: 8..=16)",
            meta.bits_per_sample
        )));
    }

    // Refuse a corrupt header before allocating the full-image grid: uncompressed and
    // Lossless-JPEG payloads cannot encode fewer than one bit per sample.
    let declared_samples = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(spp))
        .ok_or_else(|| Error::msg("DNG sample count overflows usize"))?;
    if !declared_samples_fit_payload(meta.compression, declared_samples, buf.len()) {
        return Err(Error::msg(format!(
            "DNG declares {declared_samples} samples in a {w}x{h}x{spp} image but the file \
             carries only {} bytes (at least one bit per sample is required)",
            buf.len()
        )));
    }

    // Stage 1: decode the raw IFD exactly as stored. `OpcodeList1` operates in this
    // full-image coordinate space, before black subtraction and before the ActiveArea crop.
    //
    // Uncompressed and Lossless-JPEG grids are bounded by the payload (one bit per sample),
    // but a JPEG-XL codestream has no such lower bound, so a corrupt header can still declare
    // a grid larger than the process can hold. Allocate fallibly: an impossible declaration
    // becomes a decode error instead of an allocator abort.
    let mut raw = if raw_alloc_sabotage() {
        vec![0.0_f64; declared_samples]
    } else {
        let mut raw = Vec::new();
        raw.try_reserve_exact(declared_samples).map_err(|_| {
            Error::msg(format!(
                "DNG declares {declared_samples} samples in a {w}x{h}x{spp} image, which \
                 cannot be allocated"
            ))
        })?;
        raw.resize(declared_samples, 0.0_f64);
        raw
    };
    let decode_block = |slice: &[u8], bw: usize, bh: usize| -> Result<DecodedBlock> {
        let block = if meta.compression == COMPRESSION_UNCOMPRESSED {
            // TileWidth/TileLength are untrusted u32 tags independent of the (bounded) image
            // dimensions, so the block product itself must be checked before it feeds an
            // allocation or an index calculation.
            let block_samples = if block_overflow_sabotage() {
                bw * bh * spp
            } else {
                bw.checked_mul(bh)
                    .and_then(|n| n.checked_mul(spp))
                    .ok_or_else(|| {
                        Error::msg(format!(
                            "DNG block {bw}x{bh}x{spp} sample count overflows usize"
                        ))
                    })?
            };
            let samples: Vec<f64> = if is_float {
                unpack_uncompressed_float_block(
                    slice,
                    block_samples,
                    meta.bits_per_sample,
                    layout.little_endian,
                )?
                .into_iter()
                .map(f64::from)
                .collect()
            } else {
                unpack_uncompressed_block(
                    slice,
                    block_samples,
                    meta.bits_per_sample,
                    layout.little_endian,
                )?
                .into_iter()
                .map(|v| v as f64)
                .collect()
            };
            DecodedBlock {
                width: bw,
                height: bh,
                samples,
            }
        } else if meta.compression == COMPRESSION_JPEG_XL {
            decode_jpeg_xl_block(slice, bw, bh, spp, meta.bits_per_sample, is_float)?
        } else {
            let (jw, jh, jc, jdata) = decode_lossless_jpeg_sof3(slice)?;
            // The codestream must carry exactly the block's sample layout: `spp` components at
            // the block width. A samples-per-row product check alone (`jw * jc == bw * spp`)
            // would accept e.g. a 2-component stream at half the width and silently
            // reinterpret its samples as single-component pixels. The codestream may only be
            // taller than the block (edge strips/tiles written at nominal tile height).
            if jc != spp || jw != bw || jh < bh {
                return Err(Error::msg(format!(
                    "Lossless JPEG block layout {jw}x{jh}x{jc} components is incompatible with \
                     DNG block {bw}x{bh}x{spp}"
                )));
            }
            DecodedBlock {
                width: bw,
                height: bh,
                samples: jdata[..bw * bh * spp].iter().map(|&v| v as f64).collect(),
            }
        };
        Ok(block)
    };

    if !layout.tile_offsets.is_empty() && layout.tile_width > 0 && layout.tile_length > 0 {
        let tw = layout.tile_width as usize;
        let th = layout.tile_length as usize;
        let tiles_x = w.div_ceil(tw);
        let tiles_y = h.div_ceil(th);
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let tid = ty * tiles_x + tx;
                if tid >= layout.tile_offsets.len() || tid >= layout.tile_byte_counts.len() {
                    return Err(Error::msg("DNG tile table truncated"));
                }
                let off = layout.tile_offsets[tid] as usize;
                let len = layout.tile_byte_counts[tid] as usize;
                if off.saturating_add(len) > buf.len() {
                    return Err(Error::msg("DNG tile offset/length exceeds file size"));
                }
                let tile = decode_block(&buf[off..off + len], tw, th)?;
                let copy_w = tw.min(w - tx * tw);
                let copy_h = th.min(h - ty * th);
                if tile.width < copy_w || tile.height < copy_h {
                    return Err(Error::msg(format!(
                        "DNG tile {tx},{ty} decoded {}x{} but needs {copy_w}x{copy_h}",
                        tile.width, tile.height
                    )));
                }
                for ry in 0..copy_h {
                    let dst_y = ty * th + ry;
                    let src_row = ry * tile.width * spp;
                    let dst_row = (dst_y * w + tx * tw) * spp;
                    raw[dst_row..dst_row + copy_w * spp]
                        .copy_from_slice(&tile.samples[src_row..src_row + copy_w * spp]);
                }
            }
        }
    } else if !layout.strip_offsets.is_empty() {
        let rps = (layout.rows_per_strip as usize).max(1);
        for (si, &off_u32) in layout.strip_offsets.iter().enumerate() {
            let y0 = si * rps;
            if y0 >= h {
                break;
            }
            let bh = rps.min(h - y0);
            let off = off_u32 as usize;
            let len = layout
                .strip_byte_counts
                .get(si)
                .copied()
                .map(|v| v as usize)
                .unwrap_or_else(|| buf.len().saturating_sub(off));
            if off.saturating_add(len) > buf.len() {
                return Err(Error::msg("DNG strip offset/length exceeds file size"));
            }
            let strip = decode_block(&buf[off..off + len], w, bh)?;
            if strip.width < w || strip.height < bh {
                return Err(Error::msg(format!(
                    "DNG strip {si} decoded {}x{} but needs {w}x{bh}",
                    strip.width, strip.height
                )));
            }
            let dst_off = y0 * w * spp;
            raw[dst_off..dst_off + w * bh * spp].copy_from_slice(&strip.samples[..w * bh * spp]);
        }
    } else {
        return Err(Error::msg(
            "DNG contains neither StripOffsets (273) nor TileOffsets (324) — header-only file has no pixel payload",
        ));
    }

    // `RowInterleaveFactor`/`ColumnInterleaveFactor` permute the whole stored image; they do
    // not decompose across tiles or strips, so undo them only after every block is assembled.
    if row_if > 1 || col_if > 1 {
        raw = deinterleave_block(&raw, w, h, spp, row_if, col_if);
    }

    let raw_bounds = DngImageBounds {
        top: 0.0,
        left: 0.0,
        width: w as f64,
        height: h as f64,
    };
    let list1_clip = if is_float {
        None
    } else {
        Some((0.0, ((1u64 << meta.bits_per_sample.min(16)) - 1) as f64))
    };
    apply_opcode_list(&opcodes.list1, &mut raw, w, h, spp, raw_bounds, list1_clip)?;

    // Stage 2: black subtraction and rescaling on the ActiveArea-cropped image. DNG 1.7.1
    // anchors both the CFA pattern and the BlackLevel repeat pattern at the ActiveArea
    // top-left, and BlackLevelDeltaH/V are indexed by ActiveArea column/row. `OpcodeList2`
    // applies in this cropped coordinate space, before demosaic; `OpcodeList3` after.
    let (top, left, bottom, right) = match layout.active_area {
        Some([t, l, b, r]) => {
            let (t, l, b, r) = (t as usize, l as usize, b as usize, r as usize);
            if b <= t || r <= l || b > h || r > w {
                return Err(Error::msg(format!(
                    "DNG ActiveArea [{t}, {l}, {b}, {r}] is empty or outside the {w}x{h} image"
                )));
            }
            (t, l, b, r)
        }
        None => (0, 0, h, w),
    };
    let aw = right - left;
    let ah = bottom - top;
    let cfa = meta.photometric == PHOTOMETRIC_CFA && spp == 1;
    let planes = if cfa { 1 } else { spp };
    let (repeat_rows, repeat_cols) = (
        layout.black_level_repeat.0.max(1) as usize,
        layout.black_level_repeat.1.max(1) as usize,
    );

    let default_white = if is_float {
        1.0
    } else {
        ((1u64 << meta.bits_per_sample.min(16)) - 1) as f64
    };
    let white_level = |plane: usize| -> f64 {
        if layout.white_level_tagged {
            layout
                .white_levels
                .get(plane)
                .or_else(|| layout.white_levels.first())
                .copied()
                .unwrap_or(default_white)
        } else {
            default_white
        }
    };
    let pattern_black = |row: usize, col: usize, plane: usize| -> f64 {
        let idx =
            ((row % repeat_rows) * repeat_cols + (col % repeat_cols)) * spp + plane.min(spp - 1);
        layout
            .black_levels
            .get(idx)
            .or_else(|| layout.black_levels.get(plane))
            .or_else(|| layout.black_levels.first())
            .copied()
            .unwrap_or(meta.black_level)
    };
    // DNG 1.7.1 Chapter 5 / SDK `dng_linearization_info::MaxBlackLevel`: the rescale
    // denominator is `WhiteLevel - max(BlackLevel pattern + per-phase DeltaH/DeltaV)`.
    let max_black = |plane: usize| -> f64 {
        let phase_max = |table: &[f64], modulus: usize| -> Vec<f64> {
            let mut out = vec![0.0_f64; modulus.max(1)];
            for (i, &v) in table.iter().enumerate() {
                let slot = &mut out[i % modulus.max(1)];
                if i < modulus.max(1) {
                    *slot = v;
                } else {
                    *slot = slot.max(v);
                }
            }
            out
        };
        let delta_h = phase_max(&layout.black_level_delta_h, repeat_cols);
        let delta_v = phase_max(&layout.black_level_delta_v, repeat_rows);
        let mut best = f64::NEG_INFINITY;
        for row in 0..repeat_rows {
            for col in 0..repeat_cols {
                let v = pattern_black(row, col, plane)
                    + delta_h[col % repeat_cols]
                    + delta_v[row % repeat_rows];
                best = best.max(v);
            }
        }
        if best.is_finite() { best } else { 0.0 }
    };
    let white_levels: Vec<f64> = (0..planes).map(white_level).collect();
    // Integer data needs a denominator of at least one code value; floating-point DNGs are
    // scene-referred, where `WhiteLevel - BlackLevel` can be a small positive fraction (e.g.
    // WhiteLevel 1.0, BlackLevel 0.5). Clamping that to 1.0 would halve every float sample.
    let denom_floor = if is_float { 1e-12 } else { 1.0 };
    let denoms: Vec<f64> = (0..planes)
        .map(|plane| (white_levels[plane] - max_black(plane)).max(denom_floor))
        .collect();

    let mut stage2 = vec![0.0_f64; aw * ah * planes];
    for y in 0..ah {
        for x in 0..aw {
            for plane in 0..planes {
                let src_plane = if cfa { 0 } else { plane };
                let raw_v = raw[((y + top) * w + (x + left)) * spp + src_plane];
                let black = pattern_black(y, x, plane)
                    + layout.black_level_delta_h.get(x).copied().unwrap_or(0.0)
                    + layout.black_level_delta_v.get(y).copied().unwrap_or(0.0);
                stage2[(y * aw + x) * planes + plane] = ((raw_v - black) / denoms[plane]).max(0.0);
            }
        }
    }

    // Stage 2 has consumed every sample of `raw`; release the full-resolution mosaic before
    // demosaic allocates the RGB frame. At 50 MP a CFA mosaic is 0.4 GB of `f64`; holding it
    // until the end of the function doubles the live set during demosaic and the luma sweep.
    drop(raw);

    let active_bounds = DngImageBounds {
        top: 0.0,
        left: 0.0,
        width: aw as f64,
        height: ah as f64,
    };
    // The DNG 1.7.1 logical range of 0.0..1.0 for OpcodeList2/3 applies to integer images.
    // Floating-point DNGs are scene-referred and may legitimately carry values above 1.0;
    // clipping them after each opcode would destroy highlight energy.
    let list2_3_clip = if is_float { None } else { Some((0.0, 1.0)) };
    apply_opcode_list(
        &opcodes.list2,
        &mut stage2,
        aw,
        ah,
        planes,
        active_bounds,
        list2_3_clip,
    )?;

    let mut rgb: Vec<[f64; 3]> = if cfa {
        let pat = meta.cfa_pattern.unwrap_or(CfaPattern::Gbrg);
        demosaic_malvar_he_cutler(&stage2, aw, ah, pat)
    } else {
        let mut out = vec![[0.0_f64; 3]; aw * ah];
        for (i, px) in out.iter_mut().enumerate() {
            for (c, dst) in px.iter_mut().enumerate() {
                *dst = stage2[i * planes + c.min(planes - 1)];
            }
        }
        out
    };
    // Demosaic has copied everything it needs out of `stage2`. Freeing it here keeps the
    // peak at `stage2 + rgb` instead of `stage2 + rgb + flat` when OpcodeList3 runs, and at
    // rgb + luma afterwards. At 50 MP these are 0.4 GB, 1.2 GB and 1.2 GB buffers.
    drop(stage2);

    if !opcodes.list3.is_empty() {
        let mut flat = vec![0.0_f64; aw * ah * 3];
        for (i, px) in rgb.iter().enumerate() {
            flat[i * 3..i * 3 + 3].copy_from_slice(px);
        }
        apply_opcode_list(
            &opcodes.list3,
            &mut flat,
            aw,
            ah,
            3,
            active_bounds,
            list2_3_clip,
        )?;
        for (i, px) in rgb.iter_mut().enumerate() {
            px.copy_from_slice(&flat[i * 3..i * 3 + 3]);
        }
    }
    let (out_w, out_h) = (aw, ah);

    let luma: Vec<f64> = rgb
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();

    // EXIF `Orientation` (tag 274, written in IFD0 by DNG cameras) applies to the developed
    // image. It is applied only here, after demosaic: rotating the CFA mosaic itself would
    // change the Bayer phase. `parse_exif_intrinsics_at(buf, 0)` is the same walker the
    // JPEG APP1 / PNG eXIf paths use. `meta.main_width`/`main_height` stay in stored-image
    // coordinates (sensor width for intrinsics); the returned frame is canonical.
    let orientation = parse_exif_intrinsics_at(buf, 0)
        .ok()
        .and_then(|e| e.orientation)
        .and_then(ExifOrientation::from_tag);
    let (out_w, out_h, rgb, luma) = apply_exif_orientation(
        orientation.unwrap_or(ExifOrientation::Identity),
        out_w,
        out_h,
        rgb,
        luma,
    );

    Ok(DecodedDngImage {
        meta,
        width: out_w,
        height: out_h,
        rgb,
        luma,
        orientation,
    })
}

/// Read and decode a DNG file from disk into linear `f64` RGB + luminance buffers.
pub fn decode_dng_file(path: &Path) -> Result<DecodedDngImage> {
    let bytes = fs::read(path)
        .map_err(|e| Error::msg(format!("cannot read DNG `{}`: {e}", path.display())))?;
    decode_dng_bytes(&bytes)
}

/// TIFF stores any value of four bytes or less inline in the entry's value field. An
/// `OpcodeList` whose serialized length is exactly four bytes is an empty list (a zero BE
/// opcode count); writing its file offset into the value field instead makes a reader parse
/// the offset as the count. Longer lists are addressed by offset.
fn opcode_list_entry_value(list: &[u8], offset: u32) -> [u8; 4] {
    if list.len() <= 4 {
        let mut inline = [0u8; 4];
        inline[..list.len()].copy_from_slice(list);
        inline
    } else {
        offset.to_le_bytes()
    }
}

/// Build a valid binary DNG 1.7 file WITH real pixel data (either `COMPRESSION_UNCOMPRESSED`
/// 16-bit strip or `COMPRESSION_LOSSLESS_JPEG` SOF3 strip) + SubIFD + `OpcodeList2/3`.
pub fn build_synthetic_dng_with_pixels(
    meta: &DngMetadata,
    samples_u16: &[u16],
    samples_per_pixel: u16,
    use_lossless_jpeg: bool,
) -> Vec<u8> {
    let w = meta.main_width as usize;
    let h = meta.main_height as usize;
    let spp = samples_per_pixel.max(1) as usize;
    assert_eq!(samples_u16.len(), w * h * spp);

    let pixel_blob: Vec<u8> = if use_lossless_jpeg {
        encode_lossless_jpeg_sof3(
            samples_u16,
            w,
            h,
            spp,
            meta.bits_per_sample.clamp(8, 16) as u8,
        )
    } else {
        // DNG/TIFF: 8- and 16-bit samples are stored as whole bytes/words; every other
        // depth is packed continuously MSB-first (FillOrder 1) regardless of file endianness.
        let bps = meta.bits_per_sample;
        let mut b = Vec::with_capacity(samples_u16.len() * 2);
        match bps {
            8 => b.extend(samples_u16.iter().map(|&v| v as u8)),
            16 => {
                for &v in samples_u16 {
                    b.extend_from_slice(&v.to_le_bytes());
                }
            }
            _ => {
                assert!(
                    bps <= 16,
                    "synthetic builder supports at most 16-bit samples"
                );
                let mask = (1u64 << bps) - 1;
                let mut bit_buf = 0u64;
                let mut bit_cnt = 0u32;
                for &v in samples_u16 {
                    bit_buf = (bit_buf << bps) | ((v as u64) & mask);
                    bit_cnt += bps as u32;
                    while bit_cnt >= 8 {
                        bit_cnt -= 8;
                        b.push(((bit_buf >> bit_cnt) & 0xFF) as u8);
                    }
                }
                if bit_cnt > 0 {
                    b.push(((bit_buf << (8 - bit_cnt)) & 0xFF) as u8);
                }
            }
        }
        b
    };

    // Encode OpcodeList2 & OpcodeList3 using the same serializer logic.
    let mut op2 = Vec::new();
    op2.extend_from_slice(&(meta.gain_maps.len() as u32).to_be_bytes());
    for gm in &meta.gain_maps {
        let mut p = Vec::new();
        for &v in &[
            gm.top,
            gm.left,
            gm.bottom,
            gm.right,
            gm.plane,
            gm.planes,
            gm.row_pitch,
            gm.col_pitch,
            gm.map_points_v,
            gm.map_points_h,
        ] {
            p.extend_from_slice(&v.to_be_bytes());
        }
        p.extend_from_slice(&gm.map_spacing_v.to_be_bytes());
        p.extend_from_slice(&gm.map_spacing_h.to_be_bytes());
        p.extend_from_slice(&gm.map_origin_v.to_be_bytes());
        p.extend_from_slice(&gm.map_origin_h.to_be_bytes());
        p.extend_from_slice(&gm.map_planes.to_be_bytes());
        for &g in &gm.gains {
            p.extend_from_slice(&g.to_be_bytes());
        }
        op2.extend_from_slice(&OPCODE_GAIN_MAP.to_be_bytes());
        op2.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        op2.extend_from_slice(&0u32.to_be_bytes());
        op2.extend_from_slice(&(p.len() as u32).to_be_bytes());
        op2.extend_from_slice(&p);
    }

    let mut op3_count = 0u32;
    let mut op3_body = Vec::new();
    if let Some(v) = &meta.vignette {
        op3_count += 1;
        let mut p = Vec::with_capacity(56);
        for &k in &v.k {
            p.extend_from_slice(&k.to_be_bytes());
        }
        p.extend_from_slice(&v.cx_hat.to_be_bytes());
        p.extend_from_slice(&v.cy_hat.to_be_bytes());
        op3_body.extend_from_slice(&OPCODE_FIX_VIGNETTE_RADIAL.to_be_bytes());
        op3_body.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        op3_body.extend_from_slice(&0u32.to_be_bytes());
        op3_body.extend_from_slice(&(p.len() as u32).to_be_bytes());
        op3_body.extend_from_slice(&p);
    }
    if let Some(wr) = &meta.warp_rectilinear {
        op3_count += 1;
        let mut p = Vec::new();
        p.extend_from_slice(&(wr.planes.len() as u32).to_be_bytes());
        for pl in &wr.planes {
            for &k in &pl.k {
                p.extend_from_slice(&k.to_be_bytes());
            }
            for &m in &pl.m {
                p.extend_from_slice(&m.to_be_bytes());
            }
        }
        p.extend_from_slice(&wr.cx_hat.to_be_bytes());
        p.extend_from_slice(&wr.cy_hat.to_be_bytes());
        op3_body.extend_from_slice(&OPCODE_WARP_RECTILINEAR.to_be_bytes());
        op3_body.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        op3_body.extend_from_slice(&0u32.to_be_bytes());
        op3_body.extend_from_slice(&(p.len() as u32).to_be_bytes());
        op3_body.extend_from_slice(&p);
    }
    let mut op3 = Vec::new();
    op3.extend_from_slice(&op3_count.to_be_bytes());
    op3.extend_from_slice(&op3_body);

    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());

    let subifd_off = 64u32;
    let write_entry = |dst: &mut Vec<u8>, tag: u16, typ: u16, count: u32, val: [u8; 4]| {
        dst.extend_from_slice(&tag.to_le_bytes());
        dst.extend_from_slice(&typ.to_le_bytes());
        dst.extend_from_slice(&count.to_le_bytes());
        dst.extend_from_slice(&val);
    };

    out.extend_from_slice(&4u16.to_le_bytes());
    write_entry(
        &mut out,
        TAG_IMAGE_WIDTH,
        4,
        1,
        meta.preview_width.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_IMAGE_LENGTH,
        4,
        1,
        meta.preview_height.to_le_bytes(),
    );
    write_entry(&mut out, TAG_SUB_IFDS, 4, 1, subifd_off.to_le_bytes());
    write_entry(&mut out, TAG_DNG_VERSION, 1, 4, meta.dng_version);
    out.extend_from_slice(&0u32.to_le_bytes());
    while out.len() < subifd_off as usize {
        out.push(0);
    }

    // SubIFD has 15 entries -> 2 + 15*12 + 4 = 186 bytes -> payloads start at offset 256.
    let op2_off = 256u32;
    let op3_off = op2_off + (op2.len() as u32);
    let pix_off = op3_off + (op3.len() as u32);
    let comp = if use_lossless_jpeg {
        COMPRESSION_LOSSLESS_JPEG
    } else {
        COMPRESSION_UNCOMPRESSED
    };
    let cfa_bytes = meta.cfa_pattern.unwrap_or(CfaPattern::Gbrg).to_bytes();

    out.extend_from_slice(&15u16.to_le_bytes());
    write_entry(
        &mut out,
        TAG_NEW_SUBFILE_TYPE,
        4,
        1,
        meta.new_subfile_type.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_IMAGE_WIDTH,
        4,
        1,
        meta.main_width.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_IMAGE_LENGTH,
        4,
        1,
        meta.main_height.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_BITS_PER_SAMPLE,
        3,
        1,
        (meta.bits_per_sample as u32).to_le_bytes(),
    );
    write_entry(&mut out, TAG_COMPRESSION, 3, 1, (comp as u32).to_le_bytes());
    write_entry(
        &mut out,
        TAG_PHOTOMETRIC,
        3,
        1,
        (meta.photometric as u32).to_le_bytes(),
    );
    write_entry(&mut out, TAG_STRIP_OFFSETS, 4, 1, pix_off.to_le_bytes());
    write_entry(
        &mut out,
        TAG_SAMPLES_PER_PIXEL,
        3,
        1,
        (spp as u32).to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_ROWS_PER_STRIP,
        4,
        1,
        meta.main_height.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_STRIP_BYTE_COUNTS,
        4,
        1,
        (pixel_blob.len() as u32).to_le_bytes(),
    );
    write_entry(&mut out, TAG_CFA_PATTERN, 1, 4, cfa_bytes);
    write_entry(
        &mut out,
        TAG_BLACK_LEVEL,
        4,
        1,
        (meta.black_level.round() as u32).to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_WHITE_LEVEL,
        4,
        1,
        (meta.white_level.round() as u32).to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_OPCODE_LIST_2,
        7,
        op2.len() as u32,
        opcode_list_entry_value(&op2, op2_off),
    );
    write_entry(
        &mut out,
        TAG_OPCODE_LIST_3,
        7,
        op3.len() as u32,
        opcode_list_entry_value(&op3, op3_off),
    );
    out.extend_from_slice(&0u32.to_le_bytes());
    while out.len() < op2_off as usize {
        out.push(0);
    }
    out.extend_from_slice(&op2);
    out.extend_from_slice(&op3);
    out.extend_from_slice(&pixel_blob);
    out
}

/// Build a valid binary DNG 1.7 file with an IFD0 preview thumbnail + high-res SubIFD +
/// `OpcodeList2` (`GainMap`) + `OpcodeList3` (`FixVignetteRadial` + 3-plane `WarpRectilinear`)
/// for round-trip testing and synthetic optical calibration fixtures.
pub fn build_synthetic_dng_17(meta: &DngMetadata) -> Vec<u8> {
    // Encode OpcodeList2 (GainMaps)
    let mut op2 = Vec::new();
    op2.extend_from_slice(&(meta.gain_maps.len() as u32).to_be_bytes());
    for gm in &meta.gain_maps {
        let mut p = Vec::new();
        for &v in &[
            gm.top,
            gm.left,
            gm.bottom,
            gm.right,
            gm.plane,
            gm.planes,
            gm.row_pitch,
            gm.col_pitch,
            gm.map_points_v,
            gm.map_points_h,
        ] {
            p.extend_from_slice(&v.to_be_bytes());
        }
        p.extend_from_slice(&gm.map_spacing_v.to_be_bytes());
        p.extend_from_slice(&gm.map_spacing_h.to_be_bytes());
        p.extend_from_slice(&gm.map_origin_v.to_be_bytes());
        p.extend_from_slice(&gm.map_origin_h.to_be_bytes());
        p.extend_from_slice(&gm.map_planes.to_be_bytes());
        for &g in &gm.gains {
            p.extend_from_slice(&g.to_be_bytes());
        }
        op2.extend_from_slice(&OPCODE_GAIN_MAP.to_be_bytes());
        op2.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        op2.extend_from_slice(&0u32.to_be_bytes());
        op2.extend_from_slice(&(p.len() as u32).to_be_bytes());
        op2.extend_from_slice(&p);
    }

    // Encode OpcodeList3 (FixVignetteRadial + WarpRectilinear)
    let mut op3_count = 0u32;
    let mut op3_body = Vec::new();
    if let Some(v) = &meta.vignette {
        op3_count += 1;
        let mut p = Vec::with_capacity(56);
        for &k in &v.k {
            p.extend_from_slice(&k.to_be_bytes());
        }
        p.extend_from_slice(&v.cx_hat.to_be_bytes());
        p.extend_from_slice(&v.cy_hat.to_be_bytes());
        op3_body.extend_from_slice(&OPCODE_FIX_VIGNETTE_RADIAL.to_be_bytes());
        op3_body.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        op3_body.extend_from_slice(&0u32.to_be_bytes());
        op3_body.extend_from_slice(&(p.len() as u32).to_be_bytes());
        op3_body.extend_from_slice(&p);
    }
    if let Some(w) = &meta.warp_rectilinear {
        op3_count += 1;
        let mut p = Vec::new();
        p.extend_from_slice(&(w.planes.len() as u32).to_be_bytes());
        for pl in &w.planes {
            for &k in &pl.k {
                p.extend_from_slice(&k.to_be_bytes());
            }
            for &m in &pl.m {
                p.extend_from_slice(&m.to_be_bytes());
            }
        }
        p.extend_from_slice(&w.cx_hat.to_be_bytes());
        p.extend_from_slice(&w.cy_hat.to_be_bytes());
        op3_body.extend_from_slice(&OPCODE_WARP_RECTILINEAR.to_be_bytes());
        op3_body.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        op3_body.extend_from_slice(&0u32.to_be_bytes());
        op3_body.extend_from_slice(&(p.len() as u32).to_be_bytes());
        op3_body.extend_from_slice(&p);
    }
    let mut op3 = Vec::new();
    op3.extend_from_slice(&op3_count.to_be_bytes());
    op3.extend_from_slice(&op3_body);

    // Assemble little-endian TIFF header + IFD0 (preview) + SubIFD (50MP main) + opcode blobs
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at byte 8

    // IFD0 has 4 entries -> 2 + 4*12 + 4 = 54 bytes -> SubIFD starts at offset 64 (aligned)
    let subifd_off = 64u32;
    let write_entry = |dst: &mut Vec<u8>, tag: u16, typ: u16, count: u32, val: [u8; 4]| {
        dst.extend_from_slice(&tag.to_le_bytes());
        dst.extend_from_slice(&typ.to_le_bytes());
        dst.extend_from_slice(&count.to_le_bytes());
        dst.extend_from_slice(&val);
    };

    out.extend_from_slice(&4u16.to_le_bytes());
    write_entry(
        &mut out,
        TAG_IMAGE_WIDTH,
        4,
        1,
        meta.preview_width.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_IMAGE_LENGTH,
        4,
        1,
        meta.preview_height.to_le_bytes(),
    );
    write_entry(&mut out, TAG_SUB_IFDS, 4, 1, subifd_off.to_le_bytes());
    write_entry(&mut out, TAG_DNG_VERSION, 1, 4, meta.dng_version);
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    while out.len() < subifd_off as usize {
        out.push(0);
    }

    // SubIFD has 11 entries -> 2 + 11*12 + 4 = 138 bytes -> payload starts at offset 208
    let op2_off = 208u32;
    let op3_off = op2_off + (op2.len() as u32);
    let cfa_bytes = meta.cfa_pattern.unwrap_or(CfaPattern::Gbrg).to_bytes();

    out.extend_from_slice(&11u16.to_le_bytes());
    write_entry(
        &mut out,
        TAG_NEW_SUBFILE_TYPE,
        4,
        1,
        meta.new_subfile_type.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_IMAGE_WIDTH,
        4,
        1,
        meta.main_width.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_IMAGE_LENGTH,
        4,
        1,
        meta.main_height.to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_BITS_PER_SAMPLE,
        3,
        1,
        (meta.bits_per_sample as u32).to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_COMPRESSION,
        3,
        1,
        (meta.compression as u32).to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_PHOTOMETRIC,
        3,
        1,
        (meta.photometric as u32).to_le_bytes(),
    );
    write_entry(&mut out, TAG_CFA_PATTERN, 1, 4, cfa_bytes);
    write_entry(
        &mut out,
        TAG_BLACK_LEVEL,
        4,
        1,
        (meta.black_level.round() as u32).to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_WHITE_LEVEL,
        4,
        1,
        (meta.white_level.round() as u32).to_le_bytes(),
    );
    write_entry(
        &mut out,
        TAG_OPCODE_LIST_2,
        7,
        op2.len() as u32,
        opcode_list_entry_value(&op2, op2_off),
    );
    write_entry(
        &mut out,
        TAG_OPCODE_LIST_3,
        7,
        op3.len() as u32,
        opcode_list_entry_value(&op3, op3_off),
    );
    out.extend_from_slice(&0u32.to_le_bytes());
    while out.len() < op2_off as usize {
        out.push(0);
    }
    out.extend_from_slice(&op2);
    out.extend_from_slice(&op3);
    out
}

// ============================================================================
// 3. Malvar–He–Cutler (ICASSP 2004) 5×5 Gradient-Corrected f64 CFA Demosaicing
// ============================================================================

/// Demosaic a linear single-plane Bayer CFA image (`width × height`, values in `[0, 1]`)
/// into full linear RGB `Vec<[f64; 3]>` using the exact 5×5 Malvar–He–Cutler (2004)
/// high-quality linear gradient-corrected interpolation kernel in IEEE-754 `f64`.
pub fn demosaic_malvar_he_cutler(
    cfa: &[f64],
    width: usize,
    height: usize,
    pattern: CfaPattern,
) -> Vec<[f64; 3]> {
    let mut rgb = vec![[0.0_f64; 3]; width * height];
    let at = |x: isize, y: isize| -> f64 {
        let cx = x.clamp(0, (width as isize) - 1) as usize;
        let cy = y.clamp(0, (height as isize) - 1) as usize;
        cfa[cy * width + cx]
    };

    for y in 0..height {
        let yi = y as isize;
        for x in 0..width {
            let xi = x as isize;
            let c = at(xi, yi);
            let ch = pattern.color_at(x, y);
            let mut out = [0.0_f64; 3];

            if ch == 1 {
                // Green pixel: check whether left/right neighbors are Red or Blue
                let horiz_is_red = pattern.color_at(x ^ 1, y) == 0;
                // 5x5 MHC cross-gradient kernel for R/B at G sites
                let h_est = (5.0 * c + 4.0 * (at(xi - 1, yi) + at(xi + 1, yi))
                    - (at(xi - 2, yi)
                        + at(xi + 2, yi)
                        + at(xi - 1, yi - 1)
                        + at(xi + 1, yi - 1)
                        + at(xi - 1, yi + 1)
                        + at(xi + 1, yi + 1))
                    + 0.5 * (at(xi, yi - 2) + at(xi, yi + 2)))
                    / 8.0;
                let v_est = (5.0 * c + 4.0 * (at(xi, yi - 1) + at(xi, yi + 1))
                    - (at(xi, yi - 2)
                        + at(xi, yi + 2)
                        + at(xi - 1, yi - 1)
                        + at(xi + 1, yi - 1)
                        + at(xi - 1, yi + 1)
                        + at(xi + 1, yi + 1))
                    + 0.5 * (at(xi - 2, yi) + at(xi + 2, yi)))
                    / 8.0;
                out[1] = c;
                if horiz_is_red {
                    out[0] = h_est;
                    out[2] = v_est;
                } else {
                    out[2] = h_est;
                    out[0] = v_est;
                }
            } else {
                // Red (0) or Blue (2) pixel
                let g_est = (4.0 * c
                    + 2.0 * (at(xi - 1, yi) + at(xi + 1, yi) + at(xi, yi - 1) + at(xi, yi + 1))
                    - (at(xi - 2, yi) + at(xi + 2, yi) + at(xi, yi - 2) + at(xi, yi + 2)))
                    / 8.0;
                let opp_est = (6.0 * c
                    + 2.0
                        * (at(xi - 1, yi - 1)
                            + at(xi + 1, yi - 1)
                            + at(xi - 1, yi + 1)
                            + at(xi + 1, yi + 1))
                    - 1.5 * (at(xi - 2, yi) + at(xi + 2, yi) + at(xi, yi - 2) + at(xi, yi + 2)))
                    / 8.0;
                out[ch] = c;
                out[1] = g_est;
                out[2 - ch] = opp_est;
            }
            rgb[y * width + x] = out;
        }
    }
    rgb
}

// ============================================================================
// 4. v7.0 Zero-Copy 50MP MIPI RAW10 Unpacker + OIS/IMU `meta.json` Sidecar
// ============================================================================

/// Pack 10-bit pixel values (`0..=1023`, 4 pixels per 5 bytes) into MIPI CSI-2 `RAW10` format
/// with given `row_stride` (`>= width * 5 / 4`).
pub fn pack_mipi_raw10(pixels: &[u16], width: usize, height: usize, row_stride: usize) -> Vec<u8> {
    assert_eq!(pixels.len(), width * height);
    assert_eq!(width % 4, 0, "MIPI RAW10 width must be divisible by 4");
    let packed_row = (width / 4) * 5;
    assert!(row_stride >= packed_row);

    let mut out = vec![0u8; row_stride * height];
    for y in 0..height {
        let row_src = &pixels[(y * width)..((y + 1) * width)];
        let row_dst = &mut out[(y * row_stride)..(y * row_stride + packed_row)];
        for g in 0..(width / 4) {
            let p0 = row_src[g * 4] & 0x3FF;
            let p1 = row_src[g * 4 + 1] & 0x3FF;
            let p2 = row_src[g * 4 + 2] & 0x3FF;
            let p3 = row_src[g * 4 + 3] & 0x3FF;
            row_dst[g * 5] = (p0 >> 2) as u8;
            row_dst[g * 5 + 1] = (p1 >> 2) as u8;
            row_dst[g * 5 + 2] = (p2 >> 2) as u8;
            row_dst[g * 5 + 3] = (p3 >> 2) as u8;
            row_dst[g * 5 + 4] =
                ((p0 & 3) | ((p1 & 3) << 2) | ((p2 & 3) << 4) | ((p3 & 3) << 6)) as u8;
        }
    }
    out
}

/// Unpack a MIPI CSI-2 `RAW10` frame (5 bytes → 4 × 10-bit values) into linear normalized
/// `[0.0, 1.0]` `f64` Bayer samples using `(black_level, white_level)`.
pub fn unpack_mipi_raw10_to_f64(
    raw: &[u8],
    width: usize,
    height: usize,
    row_stride: usize,
    black_level: f64,
    white_level: f64,
) -> Result<Vec<f64>> {
    if !width.is_multiple_of(4) {
        return Err(Error::msg("RAW10 width must be a multiple of 4"));
    }
    let packed_row = (width / 4) * 5;
    if row_stride < packed_row || raw.len() < row_stride * height {
        return Err(Error::msg(format!(
            "RAW10 buffer too small: got {} bytes, need at least {} ({width}x{height}, stride {row_stride})",
            raw.len(),
            row_stride * height
        )));
    }
    let inv_span = 1.0 / (white_level - black_level).max(1.0);
    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        let row_src = &raw[(y * row_stride)..(y * row_stride + packed_row)];
        let row_dst = &mut out[(y * width)..((y + 1) * width)];
        for g in 0..(width / 4) {
            let b0 = row_src[g * 5] as u16;
            let b1 = row_src[g * 5 + 1] as u16;
            let b2 = row_src[g * 5 + 2] as u16;
            let b3 = row_src[g * 5 + 3] as u16;
            let lsb = row_src[g * 5 + 4] as u16;
            let p0 = (b0 << 2) | (lsb & 3);
            let p1 = (b1 << 2) | ((lsb >> 2) & 3);
            let p2 = (b2 << 2) | ((lsb >> 4) & 3);
            let p3 = (b3 << 2) | ((lsb >> 6) & 3);
            row_dst[g * 4] = (((p0 as f64) - black_level) * inv_span).max(0.0);
            row_dst[g * 4 + 1] = (((p1 as f64) - black_level) * inv_span).max(0.0);
            row_dst[g * 4 + 2] = (((p2 as f64) - black_level) * inv_span).max(0.0);
            row_dst[g * 4 + 3] = (((p3 as f64) - black_level) * inv_span).max(0.0);
        }
    }
    Ok(out)
}

/// Closed-loop OIS Hall-sensor sample synced to the hardware camera clock (`SENSOR_TIMESTAMP`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OisSample {
    pub t_ns: i64,
    pub dx_px: f64,
    pub dy_px: f64,
}

/// 500 Hz uncalibrated gyroscope sample (`rad/s` + estimated drift bias).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ImuGyroSample {
    pub t_ns: i64,
    pub wx: f64,
    pub wy: f64,
    pub wz: f64,
    pub bx: f64,
    pub by: f64,
    pub bz: f64,
}

/// 500 Hz uncalibrated accelerometer sample (`m/s^2` + estimated bias).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ImuAccelSample {
    pub t_ns: i64,
    pub ax: f64,
    pub ay: f64,
    pub az: f64,
    pub bx: f64,
    pub by: f64,
    pub bz: f64,
}

/// Per-frame telemetry entry inside a v7.0 `meta.json` burst sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BurstFrameMeta {
    pub frame_index: usize,
    pub file_name: String,
    pub byte_length: usize,
    pub row_stride: usize,
    pub width: usize,
    pub height: usize,
    pub sensor_timestamp_ns: i64,
    pub sensor_exposure_time_ns: i64,
    pub sensor_sensitivity_iso: i32,
    pub sensor_rolling_shutter_skew_ns: i64,
    pub lens_focus_distance_diopters: f64,
    #[serde(default)]
    pub ois_samples: Vec<OisSample>,
}

/// Complete v7.0 Zero-Copy 50MP RAW10 + OIS + 500 Hz IMU burst sidecar (`meta.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BurstMetaSidecar {
    pub cfa: String,
    pub black_level: f64,
    pub white_level: f64,
    pub sensor_info_timestamp_source: i32, // 1 == REALTIME
    #[serde(default)]
    pub lens_intrinsic_calibration: [f64; 5], // fx, fy, cx, cy, s
    pub frames: Vec<BurstFrameMeta>,
    pub imu_gyro_uncal: Vec<ImuGyroSample>,
    pub imu_accel_uncal: Vec<ImuAccelSample>,
}

/// Verification report for the v7.0 Distinct-Frame Gate & Clock-Bracket Gate.
#[derive(Debug, Clone)]
pub struct BurstGateReport {
    pub distinct_frame_hashes: Vec<String>,
    pub distinct_frames_ok: bool,
    pub clock_bracket_ok: bool,
    pub min_imu_t_ns: i64,
    pub max_imu_t_ns: i64,
    pub burst_start_ns: i64,
    pub burst_end_ns: i64,
    pub ois_variance_px2: f64,
}

/// Verify both v7.0 hardware capture gates on a 6-frame `RAW10` burst + `meta.json`:
/// 1. **Distinct-Frame Gate**: structural CSI-2 RAW10 layout (a `RGGB`/`GBRG`/`BGGR`/`GRBG`
///    CFA name, `width % 4 == 0`, `row_stride >= width / 4 * 5`), exact byte length
///    (`row_stride * height`), and `SHA256(frame_i) != SHA256(frame_j)` for all `i != j`
///    (catches aliased RDI buffer reuse!). Only the packing geometry can be validated
///    before unpacking: every byte pattern is a legal RAW10 stream, so a "10-bit
///    distribution" check would have to invent sensor-content thresholds.
/// 2. **Clock-Bracket Gate**: `SENSOR_INFO_TIMESTAMP_SOURCE == 1` (`REALTIME`), every frame
///    `rolling_shutter_skew > 20_000_000 ns`, `imu_gyro_uncal.len() >= 80` strictly bracketing
///    `[frame[0].t_ns, frame[last].t_ns + skew]`, and non-zero OIS trajectory variance.
pub fn verify_burst_gates(
    meta: &BurstMetaSidecar,
    frame_blobs: &[&[u8]],
) -> Result<BurstGateReport> {
    if meta.frames.len() < 2 || frame_blobs.len() != meta.frames.len() {
        return Err(Error::msg(format!(
            "burst frame count mismatch: meta has {}, blobs has {}",
            meta.frames.len(),
            frame_blobs.len()
        )));
    }

    if !burst_layout_sabotage() {
        // `CfaPattern::parse_str` silently falls back to GBRG on an unknown string, so a
        // mistyped sidecar CFA would silently reinterpret every frame; refuse it here.
        let cfa = meta.cfa.trim().to_ascii_uppercase();
        if !matches!(cfa.as_str(), "RGGB" | "GBRG" | "BGGR" | "GRBG") {
            return Err(Error::msg(format!(
                "burst sidecar CFA `{}` is not one of RGGB/GBRG/BGGR/GRBG",
                meta.cfa
            )));
        }
    }

    let mut hashes = Vec::with_capacity(frame_blobs.len());
    let mut distinct_ok = true;
    for (i, (fm, blob)) in meta.frames.iter().zip(frame_blobs).enumerate() {
        if !burst_layout_sabotage() {
            if !fm.width.is_multiple_of(4) {
                return Err(Error::msg(format!(
                    "frame {i} width {} is not a multiple of 4; CSI-2 RAW10 packs four pixels \
                     into five bytes",
                    fm.width
                )));
            }
            let packed_row = (fm.width / 4) * 5;
            if fm.row_stride < packed_row {
                return Err(Error::msg(format!(
                    "frame {i} row stride {} cannot hold a packed RAW10 row ({packed_row} bytes)",
                    fm.row_stride
                )));
            }
        }
        let expected_len = fm.row_stride * fm.height;
        if blob.len() != expected_len {
            return Err(Error::msg(format!(
                "frame {i} byte size mismatch: got {}, expected {expected_len}",
                blob.len()
            )));
        }
        let mut h = Sha256::new();
        h.update(blob);
        let hex = format!("{:x}", h.finalize());
        if hashes.contains(&hex) {
            distinct_ok = false;
        }
        hashes.push(hex);
    }

    let burst_start_ns = meta
        .frames
        .first()
        .map(|f| f.sensor_timestamp_ns)
        .unwrap_or(0);
    let burst_end_ns = meta
        .frames
        .last()
        .map(|f| f.sensor_timestamp_ns + f.sensor_rolling_shutter_skew_ns)
        .unwrap_or(0);

    let min_imu_t_ns = meta
        .imu_gyro_uncal
        .iter()
        .map(|s| s.t_ns)
        .min()
        .unwrap_or(i64::MAX);
    let max_imu_t_ns = meta
        .imu_gyro_uncal
        .iter()
        .map(|s| s.t_ns)
        .max()
        .unwrap_or(i64::MIN);

    let all_skew_ok = meta
        .frames
        .iter()
        .all(|f| f.sensor_rolling_shutter_skew_ns > 20_000_000);

    let all_ois: Vec<OisSample> = meta
        .frames
        .iter()
        .flat_map(|f| f.ois_samples.iter().copied())
        .collect();
    let ois_variance_px2 = if all_ois.len() >= 2 {
        let mx = all_ois.iter().map(|s| s.dx_px).sum::<f64>() / (all_ois.len() as f64);
        let my = all_ois.iter().map(|s| s.dy_px).sum::<f64>() / (all_ois.len() as f64);
        all_ois
            .iter()
            .map(|s| (s.dx_px - mx).powi(2) + (s.dy_px - my).powi(2))
            .sum::<f64>()
            / (all_ois.len() as f64)
    } else {
        0.0
    };

    let clock_bracket_ok = meta.sensor_info_timestamp_source == 1
        && all_skew_ok
        && meta.imu_gyro_uncal.len() >= 80
        && min_imu_t_ns <= burst_start_ns
        && max_imu_t_ns >= burst_end_ns
        && ois_variance_px2 > 1e-6;

    Ok(BurstGateReport {
        distinct_frame_hashes: hashes,
        distinct_frames_ok: distinct_ok,
        clock_bracket_ok,
        min_imu_t_ns,
        max_imu_t_ns,
        burst_start_ns,
        burst_end_ns,
        ois_variance_px2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dng_17_subifd_routing_and_opcodelist2_3_roundtrip_and_ca_cancellation() {
        let orig = DngMetadata {
            dng_version: [1, 7, 0, 0],
            preview_width: 1024,
            preview_height: 768,
            main_width: 8160,
            main_height: 6120,
            bits_per_sample: 16,
            compression: COMPRESSION_JPEG_XL,
            photometric: PHOTOMETRIC_LINEAR_RAW,
            new_subfile_type: 16,
            subifd_routed: true,
            cfa_pattern: Some(CfaPattern::Gbrg),
            black_level: 256.0,
            white_level: 4095.0,
            gain_maps: vec![GainMapOpcode {
                top: 0,
                left: 0,
                bottom: 6120,
                right: 8160,
                plane: 0,
                planes: 4,
                row_pitch: 2,
                col_pitch: 2,
                map_points_v: 2,
                map_points_h: 2,
                map_spacing_v: 1.0,
                map_spacing_h: 1.0,
                map_origin_v: 0.0,
                map_origin_h: 0.0,
                map_planes: 1,
                gains: vec![1.25, 1.25, 1.25, 1.25],
            }],
            vignette: Some(FixVignetteRadialOpcode {
                k: [0.18, 0.04, 0.01, 0.0, 0.0],
                cx_hat: 0.5,
                cy_hat: 0.5,
            }),
            warp_rectilinear: Some(WarpRectilinearOpcode {
                planes: vec![
                    WarpPlaneCoeffs {
                        k: [1.0006, -0.024, 0.008, -0.001],
                        m: [1e-4, -1.5e-4],
                    },
                    WarpPlaneCoeffs {
                        k: [1.0000, -0.022, 0.007, -0.001],
                        m: [1e-4, -1.5e-4],
                    },
                    WarpPlaneCoeffs {
                        k: [0.9993, -0.020, 0.006, -0.001],
                        m: [1e-4, -1.5e-4],
                    },
                ],
                cx_hat: 0.5,
                cy_hat: 0.5,
            }),
            focal_length_mm: None,
            focal_length_35mm: None,
            focal_plane_x_resolution: None,
            focal_plane_y_resolution: None,
            focal_plane_resolution_unit: None,
        };

        let bytes = build_synthetic_dng_17(&orig);
        let parsed = parse_dng_bytes(&bytes).expect("parse synthetic DNG 1.7");
        assert!(
            parsed.subifd_routed,
            "must bypass IFD0 preview into SubIFD0"
        );
        assert_eq!(parsed.preview_width, 1024);
        assert_eq!(parsed.main_width, 8160);
        assert_eq!(parsed.main_height, 6120);
        assert_eq!(parsed.new_subfile_type, 16);
        assert_eq!(parsed.photometric, PHOTOMETRIC_LINEAR_RAW);
        assert_eq!(parsed.compression, COMPRESSION_JPEG_XL);
        assert_eq!(parsed.gain_maps.len(), 1);
        assert!((parsed.gain_maps[0].eval(0.5, 0.5, 0) - 1.25).abs() < 1e-6);

        let vig = parsed.vignette.expect("FixVignetteRadial parsed");
        assert!((vig.eval_gain(4080.0, 3060.0, 8160.0, 6120.0) - 1.0).abs() < 1e-12);
        assert!(vig.eval_gain(0.0, 0.0, 8160.0, 6120.0) > 1.20);

        // Analytical WarpRectilinear inverse + lateral CA cancellation (< 1e-10 px!)
        let warp = parsed
            .warp_rectilinear
            .as_ref()
            .expect("WarpRectilinear parsed");
        let (xd, yd) = warp.distort_norm(0.35, -0.25, 0);
        let (xu, yu) = warp.undistort_norm(xd, yd, 0);
        assert!((xu - 0.35).abs() < 1e-11 && (yu + 0.25).abs() < 1e-11);

        // A true white corner at undistorted (0.35, -0.25) hits different pixels on R vs G;
        // cancel_lateral_ca_px must map the Red pixel back to the EXACT Green pixel (< 1e-6 px)!
        let m = 4080.0_f64.hypot(3060.0);
        let (r_xd, r_yd) = warp.distort_norm(0.35, -0.25, 0);
        let (g_xd, g_yd) = warp.distort_norm(0.35, -0.25, 1);
        let r_px = (4080.0 + r_xd * m, 3060.0 + r_yd * m);
        let g_px = (4080.0 + g_xd * m, 3060.0 + g_yd * m);
        let raw_ca_px = (r_px.0 - g_px.0).hypot(r_px.1 - g_px.1);
        assert!(
            raw_ca_px > 0.5,
            "test case must exhibit real lateral CA (>0.5 px), got {raw_ca_px}"
        );
        let (corr_x, corr_y) = warp.cancel_lateral_ca_px(r_px.0, r_px.1, 8160.0, 6120.0, 0);
        let residual_px = (corr_x - g_px.0).hypot(corr_y - g_px.1);
        assert!(
            residual_px < 1e-6,
            "analytical CA cancellation must reduce residual below 1e-6 px, got {residual_px}"
        );

        let report = parsed.honesty_report(64, 0.31, residual_px.max(0.001));
        assert!(report.contains("SubIFD0 selected"));
        assert!(report.contains("0 resampled pixels"));
        assert!(report.contains("NewSubFileType=16"));
    }

    #[test]
    fn mipi_raw10_pack_unpack_and_burst_distinct_and_clock_gates() {
        let w = 64;
        let h = 32;
        let stride = (w / 4) * 5;
        let mut blobs = Vec::new();
        let mut frames = Vec::new();
        for f in 0..6usize {
            let mut px = vec![0u16; w * h];
            for (i, slot) in px.iter_mut().enumerate() {
                *slot = (256 + ((i * 7 + f * 37) % 700)) as u16;
            }
            let packed = pack_mipi_raw10(&px, w, h, stride);
            let unpacked = unpack_mipi_raw10_to_f64(&packed, w, h, stride, 256.0, 1023.0)
                .expect("unpack RAW10");
            for i in 0..px.len() {
                let expected = ((px[i] as f64) - 256.0) / (1023.0 - 256.0);
                assert!((unpacked[i] - expected).abs() < 1e-12);
            }
            blobs.push(packed);
            let t0 = 1_000_000_000i64 + (f as i64) * 40_000_000;
            frames.push(BurstFrameMeta {
                frame_index: f,
                file_name: format!("frame_{f}.raw10"),
                byte_length: stride * h,
                row_stride: stride,
                width: w,
                height: h,
                sensor_timestamp_ns: t0,
                sensor_exposure_time_ns: 4_000_000,
                sensor_sensitivity_iso: 100,
                sensor_rolling_shutter_skew_ns: 36_000_000,
                lens_focus_distance_diopters: 4.5,
                ois_samples: vec![OisSample {
                    t_ns: t0 + 10_000_000,
                    dx_px: 1.5 * (f as f64).sin(),
                    dy_px: 1.2 * (f as f64).cos(),
                }],
            });
        }

        // 500 Hz IMU strictly bracketing the burst
        let mut imu_gyro = Vec::new();
        let mut imu_accel = Vec::new();
        for k in 0..200 {
            let t = 950_000_000i64 + k * 2_000_000;
            imu_gyro.push(ImuGyroSample {
                t_ns: t,
                wx: 0.05 * ((k as f64) * 0.1).sin(),
                wy: -0.03 * ((k as f64) * 0.13).cos(),
                wz: 0.01,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            });
            imu_accel.push(ImuAccelSample {
                t_ns: t,
                ax: 0.0,
                ay: 0.0,
                az: 9.81,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            });
        }

        let meta = BurstMetaSidecar {
            cfa: "GBRG".into(),
            black_level: 64.0,
            white_level: 1023.0,
            sensor_info_timestamp_source: 1,
            lens_intrinsic_calibration: [6000.0, 6000.0, 4080.0, 3060.0, 0.0],
            frames,
            imu_gyro_uncal: imu_gyro,
            imu_accel_uncal: imu_accel,
        };
        let refs: Vec<&[u8]> = blobs.iter().map(|b| b.as_slice()).collect();
        let rep = verify_burst_gates(&meta, &refs).expect("verify burst gates");
        assert!(rep.distinct_frames_ok);
        assert!(rep.clock_bracket_ok);

        // Built-in sabotage check: aliasing frame 2 onto frame 1 MUST trip Distinct-Frame Gate!
        let mut aliased = refs.clone();
        aliased[2] = aliased[1];
        let rep_bad = verify_burst_gates(&meta, &aliased).expect("verify aliased burst");
        assert!(
            !rep_bad.distinct_frames_ok,
            "Distinct-Frame Gate MUST fail when two frames alias the same RDI buffer!"
        );

        // Structural RAW10 layout: `CfaPattern::parse_str` defaults an unknown CFA to GBRG,
        // and a 63-px frame cannot be packed four pixels per five bytes. Both must be
        // refused by the gate instead of surfacing later in the unpack.
        let mut bad_cfa = meta.clone();
        bad_cfa.cfa = "RGBG".into();
        assert!(
            verify_burst_gates(&bad_cfa, &refs).is_err(),
            "a non-Bayer CFA name must be refused, not defaulted to GBRG"
        );
        let mut bad_width = meta.clone();
        bad_width.frames[0].width = 63;
        assert!(
            verify_burst_gates(&bad_width, &refs).is_err(),
            "a 63-px RAW10 frame cannot be packed four pixels per five bytes"
        );
    }

    /// Minimal sidecar that passes every burst gate: three distinct 8x4 RAW10 frames at
    /// 40 ms spacing, a 500 Hz IMU strictly bracketing the burst, and two OIS samples per
    /// frame with non-zero variance.
    fn burst_gate_fixture() -> (BurstMetaSidecar, Vec<Vec<u8>>) {
        let (w, h) = (8usize, 4usize);
        let stride = (w / 4) * 5;
        let mut blobs = Vec::new();
        let mut frames = Vec::new();
        for f in 0..3usize {
            let px: Vec<u16> = (0..w * h).map(|i| (200 + i + f * 11) as u16).collect();
            blobs.push(pack_mipi_raw10(&px, w, h, stride));
            let t0 = 1_000_000_000i64 + (f as i64) * 40_000_000;
            frames.push(BurstFrameMeta {
                frame_index: f,
                file_name: format!("frame_{f}.raw10"),
                byte_length: stride * h,
                row_stride: stride,
                width: w,
                height: h,
                sensor_timestamp_ns: t0,
                sensor_exposure_time_ns: 4_000_000,
                sensor_sensitivity_iso: 100,
                sensor_rolling_shutter_skew_ns: 36_000_000,
                lens_focus_distance_diopters: 4.5,
                ois_samples: vec![
                    OisSample {
                        t_ns: t0 + 5_000_000,
                        dx_px: 0.002 * ((f + 1) as f64),
                        dy_px: 0.001,
                    },
                    OisSample {
                        t_ns: t0 + 25_000_000,
                        dx_px: 0.002 * ((f + 4) as f64),
                        dy_px: 0.002,
                    },
                ],
            });
        }
        let mut imu_gyro = Vec::new();
        let mut imu_accel = Vec::new();
        for k in 0..200i64 {
            let t = 950_000_000i64 + k * 2_000_000;
            imu_gyro.push(ImuGyroSample {
                t_ns: t,
                wx: 0.05 * ((k as f64) * 0.1).sin(),
                wy: -0.03 * ((k as f64) * 0.13).cos(),
                wz: 0.01,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            });
            imu_accel.push(ImuAccelSample {
                t_ns: t,
                ax: 0.0,
                ay: 0.0,
                az: 9.81,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            });
        }
        let meta = BurstMetaSidecar {
            cfa: "GBRG".into(),
            black_level: 64.0,
            white_level: 1023.0,
            sensor_info_timestamp_source: 1,
            lens_intrinsic_calibration: [6000.0, 6000.0, 4080.0, 3060.0, 0.0],
            frames,
            imu_gyro_uncal: imu_gyro,
            imu_accel_uncal: imu_accel,
        };
        (meta, blobs)
    }

    /// The frame timestamps define the per-frame preintegration windows. An out-of-order
    /// sidecar currently passes the gate (start/end and IMU min/max are unchanged), after
    /// which the misordered frame is integrated over a window that ends too early. The gate
    /// must refuse the sidecar instead.
    #[test]
    fn burst_gate_refuses_non_monotonic_frame_timestamps() {
        let (meta, blobs) = burst_gate_fixture();
        let refs: Vec<&[u8]> = blobs.iter().map(|b| b.as_slice()).collect();
        let rep = verify_burst_gates(&meta, &refs).expect("baseline fixture must pass");
        assert!(
            rep.clock_bracket_ok,
            "baseline fixture must pass Clock-Bracket"
        );
        let mut bad = meta.clone();
        bad.frames[1].sensor_timestamp_ns = bad.frames[2].sensor_timestamp_ns + 1;
        let err = verify_burst_gates(&bad, &refs)
            .expect_err("out-of-order frame timestamps must be refused, not integrated");
        println!("non-monotonic frames refused: {err}");
    }

    /// `sample_accel_nearest` and the OIS interpolation use `partition_point`, which requires
    /// non-decreasing timestamps. An unsorted gyro, accelerometer or per-frame OIS array
    /// currently passes the gate and silently selects the wrong bracket. The gate must refuse
    /// each unsorted stream.
    #[test]
    fn burst_gate_refuses_unsorted_imu_and_ois_samples() {
        let (meta, blobs) = burst_gate_fixture();
        let refs: Vec<&[u8]> = blobs.iter().map(|b| b.as_slice()).collect();
        let mut bad = meta.clone();
        bad.imu_gyro_uncal.swap(50, 51);
        let err = verify_burst_gates(&bad, &refs)
            .expect_err("unsorted gyro samples must be refused, not searched with partition_point");
        println!("unsorted gyro refused: {err}");
        let mut bad = meta.clone();
        bad.imu_accel_uncal.swap(50, 51);
        assert!(
            verify_burst_gates(&bad, &refs).is_err(),
            "unsorted accelerometer samples must be refused"
        );
        let mut bad = meta.clone();
        bad.frames[0].ois_samples.swap(0, 1);
        assert!(
            verify_burst_gates(&bad, &refs).is_err(),
            "unsorted OIS samples must be refused"
        );
    }

    /// The Clock-Bracket end is `timestamp + rolling_shutter_skew`. At the i64 boundary that
    /// addition currently panics in debug (and wraps in release, where the wrapped negative
    /// end can make the bracket test vacuously true). The gate must refuse the sidecar.
    #[test]
    fn burst_gate_refuses_timestamp_overflow() {
        let (meta, blobs) = burst_gate_fixture();
        let refs: Vec<&[u8]> = blobs.iter().map(|b| b.as_slice()).collect();
        let mut bad = meta.clone();
        bad.frames
            .last_mut()
            .expect("fixture has frames")
            .sensor_timestamp_ns = i64::MAX;
        let err = verify_burst_gates(&bad, &refs)
            .expect_err("timestamp + rolling-shutter skew overflow must be refused, not wrapped");
        println!("timestamp overflow refused: {err}");
    }

    #[test]
    fn malvar_he_cutler_demosaic_reconstructs_smooth_constant_color_exactly() {
        let w = 16;
        let h = 16;
        let pat = CfaPattern::Gbrg;
        let true_rgb = [0.72, 0.45, 0.28];
        let mut cfa = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                cfa[y * w + x] = true_rgb[pat.color_at(x, y)];
            }
        }
        let out = demosaic_malvar_he_cutler(&cfa, w, h, pat);
        for y in 2..(h - 2) {
            for x in 2..(w - 2) {
                let p = out[y * w + x];
                for c in 0..3 {
                    assert!(
                        (p[c] - true_rgb[c]).abs() < 1e-12,
                        "constant color demosaic error at ({x},{y}) ch {c}: {} vs {}",
                        p[c],
                        true_rgb[c]
                    );
                }
            }
        }
    }

    #[test]
    fn real_pixel_decode_uncompressed_and_lossless_jpeg_sof3_and_jxl_honesty() {
        let w = 32usize;
        let h = 24usize;
        let pat = CfaPattern::Rggb;
        let mut cfa_u16 = vec![0u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let ch = pat.color_at(x, y);
                let base = match ch {
                    0 => 2200u16,
                    1 => 1800u16,
                    _ => 1200u16,
                };
                cfa_u16[y * w + x] = base + ((x * 13 + y * 19) % 400) as u16;
            }
        }
        let base_meta = DngMetadata {
            dng_version: [1, 7, 0, 0],
            preview_width: 8,
            preview_height: 6,
            main_width: w as u32,
            main_height: h as u32,
            bits_per_sample: 14,
            compression: COMPRESSION_LOSSLESS_JPEG,
            photometric: PHOTOMETRIC_CFA,
            new_subfile_type: 0,
            subifd_routed: true,
            cfa_pattern: Some(pat),
            black_level: 256.0,
            white_level: 16383.0,
            gain_maps: Vec::new(),
            vignette: None,
            warp_rectilinear: None,
            focal_length_mm: None,
            focal_length_35mm: None,
            focal_plane_x_resolution: None,
            focal_plane_y_resolution: None,
            focal_plane_resolution_unit: None,
        };

        // 1. Uncompressed 16-bit strip DNG decode
        let raw_dng = build_synthetic_dng_with_pixels(&base_meta, &cfa_u16, 1, false);
        let dec_raw = decode_dng_bytes(&raw_dng).expect("decode uncompressed DNG");
        assert_eq!(dec_raw.width, w);
        assert_eq!(dec_raw.height, h);

        // 2. Lossless JPEG SOF3 strip DNG decode must match Uncompressed bit-for-bit!
        let ljpeg_dng = build_synthetic_dng_with_pixels(&base_meta, &cfa_u16, 1, true);
        let dec_ljpeg = decode_dng_bytes(&ljpeg_dng).expect("decode Lossless JPEG SOF3 DNG");
        assert_eq!(dec_ljpeg.rgb.len(), dec_raw.rgb.len());
        for (a, b) in dec_raw.rgb.iter().zip(dec_ljpeg.rgb.iter()) {
            for c in 0..3 {
                assert!(
                    (a[c] - b[c]).abs() < 1e-12,
                    "LJPEG SOF3 decode diverged from uncompressed: {} vs {}",
                    a[c],
                    b[c]
                );
            }
        }

        // 3. Header-only JPEG-XL (52546) without StripOffsets/TileOffsets must fail honestly
        let mut jxl_meta = base_meta.clone();
        jxl_meta.compression = COMPRESSION_JPEG_XL;
        let jxl_bytes = build_synthetic_dng_17(&jxl_meta);
        let err = decode_dng_bytes(&jxl_bytes)
            .expect_err("header-only JXL DNG must fail honestly without synthetic fallback");
        assert!(err.to_string().contains("StripOffsets"));
    }

    #[test]
    fn real_dng_17_jpeg_xl_52546_and_row_col_interleave_decode_matches_uncompressed() {
        // Real 16x12 lossless 16-bit JPEG-XL codestreams generated by libjxl `cjxl -d 0`:
        // - JXL_PLAIN: standard 16x12 RGGB CFA pattern
        // - JXL_INTER: identical 16x12 RGGB CFA with RowInterleaveFactor=2 & ColumnInterleaveFactor=2
        const JXL_PLAIN: &[u8] = &[
            0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00,
            0x00, 0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00,
            0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00,
            0x00, 0x01, 0x12, 0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x58, 0x30, 0xfc, 0x00, 0xc5,
            0x85, 0x08, 0x02, 0x01, 0x00, 0xf0, 0x03, 0x4b, 0x28, 0x25, 0xd6, 0x81, 0x82, 0x82,
            0x49, 0x46, 0xc6, 0x9b, 0x68, 0x46, 0x3c, 0xd1, 0x5e, 0x0c, 0xee, 0x77, 0x0c, 0x86,
            0x63, 0x8c, 0x88, 0x31, 0x86, 0x31, 0x46, 0xc5, 0xe0, 0xd4, 0x60, 0xf0, 0x69, 0x00,
            0x90, 0x8c, 0xc1, 0xa4, 0x40, 0xa7, 0x40, 0xa7, 0x40, 0x47, 0x5c, 0xb7, 0x40, 0xa7,
            0x40, 0xa7, 0x40, 0xa7, 0x40, 0x87, 0x2a, 0xbc, 0x20, 0x3f, 0x11, 0x24, 0x11, 0x24,
            0x11, 0x24, 0x11, 0x24, 0x11, 0x24, 0x11, 0x24, 0x11, 0x24, 0x11, 0x36, 0xb0, 0x11,
            0x44, 0x07, 0xa2, 0x03, 0xd1, 0x81, 0xe8, 0x40, 0x74, 0x20, 0x7b, 0x76, 0x3a, 0x10,
            0x1d, 0x48, 0x7e, 0x22, 0x48, 0x22, 0x48, 0x22, 0x48, 0x22, 0xc8, 0xb5, 0x7d, 0x22,
            0x48, 0x22, 0x48, 0x22, 0x48, 0x22, 0x23, 0x88, 0x0e, 0x44, 0x07, 0xa2, 0x03, 0xf9,
            0x1b, 0xd3, 0x81, 0xe8, 0x40, 0x74, 0x20, 0x3a, 0x90, 0xfc, 0x44, 0x90, 0x44, 0x90,
            0x44, 0x90, 0x44, 0x46, 0xf4, 0x90, 0x44, 0x90, 0x44, 0x90, 0x44, 0x90, 0x44, 0x46,
            0x10, 0x1d, 0x88, 0x0e, 0x44, 0x07, 0xd2, 0x00, 0xab, 0x03, 0xd1, 0x81, 0xe8, 0x40,
            0x74, 0x20, 0xf9, 0x89, 0x20, 0x89, 0x20, 0x89, 0x20, 0x16, 0xb9, 0x89, 0x20, 0x89,
            0x20, 0x89, 0x20, 0x89, 0x20, 0x89, 0x8c, 0x20, 0x3a, 0x10, 0x1d, 0x88, 0x4e, 0x84,
            0x3e, 0x44, 0x07, 0xa2, 0x03, 0xd1, 0x81, 0xe8, 0x40, 0xf2, 0x13, 0x41, 0x12, 0x41,
            0x12, 0xe9, 0xd5, 0x42, 0x12, 0x41, 0x12, 0x41, 0x12, 0x41, 0x12, 0x41, 0x12, 0x19,
            0x41, 0x74, 0x20, 0x3a, 0x90, 0x2a, 0x14, 0x1d, 0x88, 0x0e, 0x44, 0x07, 0xa2, 0x03,
            0xd1, 0x81, 0xe4, 0x27, 0x82, 0x24, 0x82, 0xd8, 0x08, 0x25, 0x82, 0x24, 0x82, 0x24,
            0x82, 0x24, 0x82, 0x24, 0x82, 0xa4, 0x06,
        ];
        const JXL_INTER: &[u8] = &[
            0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00,
            0x00, 0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00,
            0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00,
            0x00, 0x00, 0xab, 0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x58, 0x30, 0xfc, 0x00, 0xc5,
            0x85, 0x08, 0x02, 0x01, 0x00, 0x54, 0x02, 0x4b, 0x38, 0x68, 0x18, 0xc2, 0xdb, 0xa1,
            0x0a, 0x0a, 0x26, 0x19, 0x19, 0xd1, 0x89, 0x63, 0x0c, 0x6e, 0x41, 0x8c, 0xc1, 0x44,
            0xa2, 0xbd, 0x30, 0xc6, 0xe0, 0x96, 0x30, 0xc6, 0x18, 0xc6, 0x60, 0xb6, 0x63, 0x8c,
            0x8d, 0xc1, 0xd9, 0xc9, 0xff, 0x99, 0x06, 0x80, 0x09, 0x99, 0x66, 0x12, 0x11, 0x11,
            0xc5, 0x51, 0xc3, 0x24, 0x22, 0x22, 0x22, 0x46, 0x44, 0x44, 0xd4, 0x0b, 0x4e, 0x44,
            0x44, 0x44, 0xc4, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x18, 0x11, 0x11, 0x11,
            0x7d, 0x94, 0x13, 0x11, 0x11, 0x11, 0x23, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x62,
            0x44, 0x44, 0x44, 0x64, 0xc6, 0x47, 0x44, 0x44, 0x44, 0x75, 0xd4, 0x35, 0x02, 0x94,
            0x50, 0x30, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x46, 0x44, 0x44, 0x44, 0x44,
            0x44, 0x44, 0x74, 0x87, 0xc8, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x18, 0x11,
            0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x23, 0x22, 0x22, 0x50, 0x44, 0x22, 0x22, 0x22,
            0xa2, 0x75,
        ];

        let w = 16u32;
        let h = 12u32;
        let pat = CfaPattern::Rggb;
        let mut cfa_u16 = Vec::with_capacity((w * h) as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let ch = pat.color_at(x, y);
                let base = match ch {
                    0 => 2200u16,
                    1 => 1800u16,
                    _ => 1200u16,
                };
                cfa_u16.push(base + ((x * 13 + y * 19) % 400) as u16);
            }
        }
        let ref_meta = DngMetadata {
            dng_version: [1, 7, 1, 0],
            preview_width: 4,
            preview_height: 4,
            main_width: w,
            main_height: h,
            bits_per_sample: 14,
            compression: COMPRESSION_UNCOMPRESSED,
            photometric: PHOTOMETRIC_CFA,
            new_subfile_type: 0,
            subifd_routed: true,
            cfa_pattern: Some(pat),
            black_level: 256.0,
            white_level: 16383.0,
            gain_maps: Vec::new(),
            vignette: None,
            warp_rectilinear: None,
            focal_length_mm: None,
            focal_length_35mm: None,
            focal_plane_x_resolution: None,
            focal_plane_y_resolution: None,
            focal_plane_resolution_unit: None,
        };
        let raw_dng = build_synthetic_dng_with_pixels(&ref_meta, &cfa_u16, 1, false);
        let dec_raw = decode_dng_bytes(&raw_dng).expect("decode uncompressed 14-bit DNG");

        let build_jxl_dng = |payload: &[u8], rf: u16, cf: u16| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"II");
            buf.extend_from_slice(&42u16.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            let n_tags: u16 = if rf > 1 || cf > 1 { 14 } else { 12 };
            let strip_off = 8u32 + 2 + (n_tags as u32) * 12 + 4;
            let write_e = |dst: &mut Vec<u8>, tag: u16, typ: u16, cnt: u32, val: [u8; 4]| {
                dst.extend_from_slice(&tag.to_le_bytes());
                dst.extend_from_slice(&typ.to_le_bytes());
                dst.extend_from_slice(&cnt.to_le_bytes());
                dst.extend_from_slice(&val);
            };
            buf.extend_from_slice(&n_tags.to_le_bytes());
            write_e(&mut buf, TAG_IMAGE_WIDTH, 4, 1, w.to_le_bytes());
            write_e(&mut buf, TAG_IMAGE_LENGTH, 4, 1, h.to_le_bytes());
            write_e(&mut buf, TAG_BITS_PER_SAMPLE, 3, 1, 14u32.to_le_bytes());
            write_e(
                &mut buf,
                TAG_COMPRESSION,
                3,
                1,
                (COMPRESSION_JPEG_XL as u32).to_le_bytes(),
            );
            write_e(
                &mut buf,
                TAG_PHOTOMETRIC,
                3,
                1,
                (PHOTOMETRIC_CFA as u32).to_le_bytes(),
            );
            write_e(&mut buf, TAG_STRIP_OFFSETS, 4, 1, strip_off.to_le_bytes());
            write_e(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, 1u32.to_le_bytes());
            write_e(&mut buf, TAG_ROWS_PER_STRIP, 4, 1, h.to_le_bytes());
            write_e(
                &mut buf,
                TAG_STRIP_BYTE_COUNTS,
                4,
                1,
                (payload.len() as u32).to_le_bytes(),
            );
            write_e(&mut buf, TAG_CFA_PATTERN, 1, 4, [0, 1, 1, 2]);
            write_e(&mut buf, TAG_BLACK_LEVEL, 4, 1, 256u32.to_le_bytes());
            write_e(&mut buf, TAG_WHITE_LEVEL, 4, 1, 16383u32.to_le_bytes());
            if rf > 1 || cf > 1 {
                write_e(
                    &mut buf,
                    TAG_ROW_INTERLEAVE_FACTOR,
                    3,
                    1,
                    (rf as u32).to_le_bytes(),
                );
                write_e(
                    &mut buf,
                    TAG_COLUMN_INTERLEAVE_FACTOR,
                    3,
                    1,
                    (cf as u32).to_le_bytes(),
                );
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            assert_eq!(buf.len(), strip_off as usize);
            buf.extend_from_slice(payload);
            buf
        };

        let dec_jxl = decode_dng_bytes(&build_jxl_dng(JXL_PLAIN, 1, 1))
            .expect("decode real DNG 1.7 JPEG-XL (52546) strip");
        let dec_jxl_inter = decode_dng_bytes(&build_jxl_dng(JXL_INTER, 2, 2))
            .expect("decode real DNG 1.7.1 interleaved JPEG-XL (52546 + 50975/52547) strip");

        assert_eq!(dec_jxl.rgb.len(), dec_raw.rgb.len());
        assert_eq!(dec_jxl_inter.rgb.len(), dec_raw.rgb.len());
        for i in 0..dec_raw.rgb.len() {
            for c in 0..3 {
                assert!(
                    (dec_jxl.rgb[i][c] - dec_raw.rgb[i][c]).abs() < 2e-4,
                    "JXL plain mismatch at px {i} ch {c}: {} vs {}",
                    dec_jxl.rgb[i][c],
                    dec_raw.rgb[i][c]
                );
                assert!(
                    (dec_jxl_inter.rgb[i][c] - dec_jxl.rgb[i][c]).abs() < 1e-12,
                    "JXL 2x2 de-interleaved mismatch at px {i} ch {c}: {} vs {}",
                    dec_jxl_inter.rgb[i][c],
                    dec_jxl.rgb[i][c]
                );
            }
        }
    }

    /// Minimal 12-tag little-endian DNG carrying one Lossless-JPEG strip (`w x h`, one sample
    /// per pixel, 14-bit). The caller owns the codestream, so mismatched and degenerate block
    /// layouts can be constructed; `photometric` selects CFA or LinearRaw interpretation.
    fn ljpeg_strip_dng(payload: &[u8], w: u32, h: u32, photometric: u16) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let n_tags: u16 = 12;
        let strip_off = 8u32 + 2 + (n_tags as u32) * 12 + 4;
        buf.extend_from_slice(&n_tags.to_le_bytes());
        let write_e = |dst: &mut Vec<u8>, tag: u16, typ: u16, cnt: u32, val: [u8; 4]| {
            dst.extend_from_slice(&tag.to_le_bytes());
            dst.extend_from_slice(&typ.to_le_bytes());
            dst.extend_from_slice(&cnt.to_le_bytes());
            dst.extend_from_slice(&val);
        };
        write_e(&mut buf, TAG_IMAGE_WIDTH, 4, 1, w.to_le_bytes());
        write_e(&mut buf, TAG_IMAGE_LENGTH, 4, 1, h.to_le_bytes());
        write_e(&mut buf, TAG_BITS_PER_SAMPLE, 3, 1, 14u32.to_le_bytes());
        write_e(
            &mut buf,
            TAG_COMPRESSION,
            3,
            1,
            (COMPRESSION_LOSSLESS_JPEG as u32).to_le_bytes(),
        );
        write_e(
            &mut buf,
            TAG_PHOTOMETRIC,
            3,
            1,
            (photometric as u32).to_le_bytes(),
        );
        write_e(&mut buf, TAG_STRIP_OFFSETS, 4, 1, strip_off.to_le_bytes());
        write_e(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, 1u32.to_le_bytes());
        write_e(&mut buf, TAG_ROWS_PER_STRIP, 4, 1, h.to_le_bytes());
        write_e(
            &mut buf,
            TAG_STRIP_BYTE_COUNTS,
            4,
            1,
            (payload.len() as u32).to_le_bytes(),
        );
        write_e(&mut buf, TAG_CFA_PATTERN, 1, 4, [0, 1, 1, 2]);
        write_e(&mut buf, TAG_BLACK_LEVEL, 4, 1, 256u32.to_le_bytes());
        write_e(&mut buf, TAG_WHITE_LEVEL, 4, 1, 16383u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(buf.len(), strip_off as usize);
        buf.extend_from_slice(payload);
        buf
    }

    /// A Lossless-JPEG strip/tile must carry exactly the DNG block's sample layout. Checking
    /// only the samples-per-row product (`jw * jc == bw * spp`) accepts a two-component
    /// codestream at half the width — 8 * 2 == 16 * 1 — and silently reinterprets its samples
    /// as single-component pixels. The decode must refuse the mismatch instead.
    #[test]
    fn lossless_jpeg_component_count_must_match_samples_per_pixel() {
        let (w, h) = (16u32, 4u32);
        // Two components at 8 px wide: same per-row sample product, wrong layout.
        let payload = encode_lossless_jpeg_sof3(&[1000u16; 8 * 4 * 2], 8, 4, 2, 14);
        let buf = ljpeg_strip_dng(&payload, w, h, PHOTOMETRIC_CFA);

        let err = decode_dng_bytes(&buf).expect_err(
            "a Lossless-JPEG block whose component count differs from SamplesPerPixel must be \
             refused, not silently reinterpreted",
        );
        assert!(
            err.to_string().contains("incompatible"),
            "unexpected error for the mismatched LJPEG layout: {err}"
        );
    }

    /// The strict layout gate must accept the smallest legal block and refuse degenerate or
    /// non-conformant codestreams: fewer rows than the DNG block, an empty frame, a
    /// zero-component SOF3 header, a scan without a frame header, or a reserved predictor.
    #[test]
    fn lossless_jpeg_layout_handles_one_pixel_blocks_and_degenerate_streams() {
        // 1x1 LinearRaw strip: jw == bw == 1, jc == spp == 1, jh == bh == 1.
        let one = ljpeg_strip_dng(
            &encode_lossless_jpeg_sof3(&[1000u16; 1], 1, 1, 1, 14),
            1,
            1,
            PHOTOMETRIC_LINEAR_RAW,
        );
        let dec = decode_dng_bytes(&one).expect("a 1x1 Lossless-JPEG strip is a legal block");
        assert_eq!((dec.width, dec.height), (1, 1));
        assert_eq!(dec.rgb.len(), 1);

        // A zero-height codestream inside a 16x4 block can cover none of its rows; the SOF3
        // parser refuses the empty frame and says so, rather than blaming a missing SOF3.
        let zero_rows = ljpeg_strip_dng(
            &encode_lossless_jpeg_sof3(&[], 16, 0, 1, 14),
            16,
            4,
            PHOTOMETRIC_CFA,
        );
        let err = decode_dng_bytes(&zero_rows).expect_err("a zero-height stream must be refused");
        assert!(
            err.to_string().contains("empty image"),
            "unexpected error for the zero-height LJPEG stream: {err}"
        );

        // A well-formed codestream that is merely shorter than the block (`jh < bh`) reaches
        // the block-layout gate instead: 2 rows cannot cover the 4-row strip.
        let short_rows = ljpeg_strip_dng(
            &encode_lossless_jpeg_sof3(&[1000u16; 16 * 2], 16, 2, 1, 14),
            16,
            4,
            PHOTOMETRIC_CFA,
        );
        let err =
            decode_dng_bytes(&short_rows).expect_err("a 2-row stream cannot cover a 4-row strip");
        assert!(
            err.to_string().contains("incompatible"),
            "unexpected error for the short LJPEG stream: {err}"
        );

        // A scan that arrives with no frame header at all still reports the missing SOF3.
        let no_sof = [0xFFu8, 0xD8, 0xFF, 0xDA, 0x00, 0x08, 1, 0, 0, 0, 0, 0];
        let err = decode_lossless_jpeg_sof3(&no_sof)
            .expect_err("an SOS without a preceding SOF3 must be refused");
        assert!(
            err.to_string().contains("before SOF3"),
            "unexpected error for the SOS-only stream: {err}"
        );

        // A zero-component SOF3 header is refused before any samples are read.
        let zero_components = [0xFF, 0xD8, 0xFF, 0xC3, 0x00, 0x08, 14, 0, 1, 0, 1, 0];
        let err = decode_lossless_jpeg_sof3(&zero_components)
            .expect_err("a zero-component SOF3 must be refused");
        assert!(
            err.to_string().contains("unsupported SOF3"),
            "unexpected error for the zero-component SOF3: {err}"
        );

        // A reserved predictor (T.81 allows only 1..=7) is refused instead of being decoded
        // as predictor 1. Patch the encoder's Ss byte: marker, length, Ns, Ns*(id, table).
        let mut bad_predictor = encode_lossless_jpeg_sof3(&[1000u16; 4], 2, 2, 1, 14);
        let sos = bad_predictor
            .windows(2)
            .position(|w| w == [0xFF, 0xDA])
            .expect("the encoded stream carries an SOS marker");
        bad_predictor[sos + 7] = 0;
        let err = decode_lossless_jpeg_sof3(&bad_predictor)
            .expect_err("predictor 0 is reserved and must be refused");
        assert!(
            err.to_string().contains("predictor"),
            "unexpected error for the reserved predictor: {err}"
        );
    }

    /// Hand-build a SOF3 stream with a DRI segment and RST0..RSTn markers between restart
    /// intervals (predictor 1, the same canonical table as [`encode_lossless_jpeg_sof3`]).
    ///
    /// The interval must span whole MCU rows. libjpeg-turbo's lossless compressor refuses
    /// anything else (`jclossls.c` `start_pass_lossless`: `restart_interval % MCUs_per_row`
    /// must be 0), so row-aligned intervals are the only shape real encoders emit. Prediction
    /// follows the same file: the interval's first sample predicts `2^(P-Pt-1)`, the rest of
    /// that row from the left, and the first column of later rows from above.
    fn ljpeg_stream_with_restarts(
        samples: &[u16],
        width: usize,
        height: usize,
        restart_interval: usize,
        precision: u8,
    ) -> Vec<u8> {
        assert_eq!(samples.len(), width * height);
        assert!(width > 0 && height > 0);
        assert!(restart_interval > 0 && restart_interval.is_multiple_of(width));
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI
        // DHT (table 0), identical to the production test encoder.
        let mut counts = [0u8; 16];
        counts[1] = 1;
        counts[4] = 15;
        counts[5] = 1;
        let values: Vec<u8> = (0u8..=16).collect();
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&((2 + 1 + 16 + values.len()) as u16).to_be_bytes());
        out.push(0x00);
        out.extend_from_slice(&counts);
        out.extend_from_slice(&values);
        // SOF3 (one component, no subsampling).
        out.extend_from_slice(&[0xFF, 0xC3]);
        out.extend_from_slice(&11u16.to_be_bytes());
        out.push(precision);
        out.extend_from_slice(&(height as u16).to_be_bytes());
        out.extend_from_slice(&(width as u16).to_be_bytes());
        out.push(1);
        out.extend_from_slice(&[1, 0x11, 0]);
        // DRI (restart interval in MCUs).
        out.extend_from_slice(&[0xFF, 0xDD, 0x00, 0x04]);
        out.extend_from_slice(&(restart_interval as u16).to_be_bytes());
        // SOS (predictor 1, Se = 0, Al = 0).
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 1, 0, 0]);

        let mut sym_code = [(0u32, 0u32); 17]; // (code, len) per ssss
        let mut code = 0u32;
        let mut idx = 0usize;
        for bits in 1..=16u32 {
            for _ in 0..counts[(bits - 1) as usize] {
                sym_code[values[idx] as usize] = (code, bits);
                code += 1;
                idx += 1;
            }
            code <<= 1;
        }

        let mut bit_buf = 0u64;
        let mut bit_cnt = 0u32;
        fn emit_bits(val: u32, n: u32, dst: &mut Vec<u8>, bit_buf: &mut u64, bit_cnt: &mut u32) {
            if n == 0 {
                return;
            }
            *bit_buf = (*bit_buf << n) | ((val as u64) & ((1u64 << n) - 1));
            *bit_cnt += n;
            while *bit_cnt >= 8 {
                *bit_cnt -= 8;
                let byte = ((*bit_buf >> *bit_cnt) & 0xFF) as u8;
                dst.push(byte);
                if byte == 0xFF {
                    dst.push(0x00);
                }
            }
        }
        fn flush_interval(dst: &mut Vec<u8>, bit_buf: &mut u64, bit_cnt: &mut u32) {
            // Pad the interval's final byte with 1-bits (T.81); the decoder discards them
            // via `align_and_skip_rst`.
            if *bit_cnt > 0 {
                let pad = 8 - *bit_cnt;
                emit_bits((1u32 << pad) - 1, pad, dst, bit_buf, bit_cnt);
            }
        }

        let init_pred = 1i32 << ((precision as u32) - 1);
        let mut mcu_in_interval = 0usize;
        let mut rst = 0u8;
        for y in 0..height {
            let interval_first_row = (y * width).is_multiple_of(restart_interval);
            for x in 0..width {
                let i = y * width + x;
                let pred = if mcu_in_interval == 0 {
                    init_pred
                } else if !interval_first_row && x == 0 {
                    samples[(y - 1) * width] as i32
                } else {
                    samples[i - 1] as i32
                };
                let mut diff = (samples[i] as i32 - pred) & 0xFFFF;
                if diff >= 32768 {
                    diff -= 65536;
                }
                if diff == 0 {
                    emit_bits(
                        sym_code[0].0,
                        sym_code[0].1,
                        &mut out,
                        &mut bit_buf,
                        &mut bit_cnt,
                    );
                } else if diff == -32768 {
                    emit_bits(
                        sym_code[16].0,
                        sym_code[16].1,
                        &mut out,
                        &mut bit_buf,
                        &mut bit_cnt,
                    );
                } else {
                    let ssss = 32 - diff.unsigned_abs().leading_zeros();
                    let (hc, hl) = sym_code[ssss as usize];
                    emit_bits(hc, hl, &mut out, &mut bit_buf, &mut bit_cnt);
                    let extra = if diff > 0 {
                        diff as u32
                    } else {
                        (diff + ((1i32 << ssss) - 1)) as u32
                    };
                    emit_bits(extra, ssss, &mut out, &mut bit_buf, &mut bit_cnt);
                }
                mcu_in_interval += 1;
                if mcu_in_interval == restart_interval {
                    mcu_in_interval = 0;
                    if i + 1 < samples.len() {
                        flush_interval(&mut out, &mut bit_buf, &mut bit_cnt);
                        out.push(0xFF);
                        out.push(0xD0 + rst);
                        rst = (rst + 1) % 8;
                    }
                }
            }
        }
        flush_interval(&mut out, &mut bit_buf, &mut bit_cnt);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    /// The DRI/RST path must reset the predictor at every interval boundary and consume the
    /// RSTn markers instead of decoding them as entropy data. The image below covers both
    /// intra-interval prediction rules (left for the first row, above for later rows' first
    /// column) across three restart markers.
    ///
    /// Mid-row restart intervals are a documented non-goal: libjpeg-turbo's lossless
    /// compressor refuses a DRI that is not a whole multiple of the MCU row (see
    /// [`ljpeg_stream_with_restarts`]), so no conforming encoder can produce that shape and
    /// the decoder's mid-row branch is deliberately not exercised here.
    #[test]
    fn lossless_jpeg_restart_intervals_reset_the_predictor_and_skip_rst_markers() {
        let (w, h) = (3usize, 8usize);
        let samples: Vec<u16> = vec![
            100, 102, 105, // row 0 (interval 0 starts)
            120, 118, 115, // row 1 (above-column at x = 0)
            130, 140, 150, // row 2 (interval 1 starts -> RST0 before it)
            10, 20, 30, // row 3
            200, 210, 220, // row 4 (interval 2 -> RST1 before it)
            0, 5, 10, // row 5
            255, 250, 245, // row 6 (interval 3 -> RST2 before it)
            128, 129, 127, // row 7
        ];
        let stream = ljpeg_stream_with_restarts(&samples, w, h, 6, 8);
        let rst_markers = stream
            .windows(2)
            .filter(|p| p[0] == 0xFF && (0xD0..=0xD7).contains(&p[1]))
            .count();
        assert_eq!(rst_markers, 3, "the stream must carry RST0..RST2");
        let (dw, dh, dc, decoded) =
            decode_lossless_jpeg_sof3(&stream).expect("a DRI/RST Lossless-JPEG stream must decode");
        assert_eq!((dw, dh, dc), (w, h, 1));
        assert_eq!(
            decoded, samples,
            "restart handling must reconstruct the image exactly"
        );
    }

    #[test]
    fn tiff_rational_array_black_level_and_inline_cfa_and_chained_ifd_survive_real_camera_quirks() {
        // Construct a Samsung-like TIFF with:
        // - IFD0 preview (320x240) + chained IFD1 (full 16x12 LinearRaw)
        // - 4-element RATIONAL BlackLevel [64.5, 64.25, 64.75, 64.5]
        // - Inline 4-byte CFA pattern (no offset indirection)
        let mut buf = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at 8

        let ifd1_off = 64u32;
        let write_e = |dst: &mut Vec<u8>, tag: u16, typ: u16, cnt: u32, val: [u8; 4]| {
            dst.extend_from_slice(&tag.to_le_bytes());
            dst.extend_from_slice(&typ.to_le_bytes());
            dst.extend_from_slice(&cnt.to_le_bytes());
            dst.extend_from_slice(&val);
        };
        buf.extend_from_slice(&3u16.to_le_bytes());
        write_e(&mut buf, TAG_IMAGE_WIDTH, 4, 1, 320u32.to_le_bytes());
        write_e(&mut buf, TAG_IMAGE_LENGTH, 4, 1, 240u32.to_le_bytes());
        write_e(&mut buf, TAG_DNG_VERSION, 1, 4, [1, 7, 0, 0]);
        buf.extend_from_slice(&ifd1_off.to_le_bytes()); // chained IFD1!
        while buf.len() < ifd1_off as usize {
            buf.push(0);
        }

        let bl_off = 200u32;
        buf.extend_from_slice(&6u16.to_le_bytes());
        write_e(&mut buf, TAG_IMAGE_WIDTH, 4, 1, 16u32.to_le_bytes());
        write_e(&mut buf, TAG_IMAGE_LENGTH, 4, 1, 12u32.to_le_bytes());
        write_e(
            &mut buf,
            TAG_PHOTOMETRIC,
            3,
            1,
            (PHOTOMETRIC_CFA as u32).to_le_bytes(),
        );
        write_e(&mut buf, TAG_CFA_PATTERN, 1, 4, [1, 2, 0, 1]);
        write_e(&mut buf, TAG_BLACK_LEVEL, 5, 4, bl_off.to_le_bytes()); // 4x RATIONAL
        write_e(&mut buf, TAG_WHITE_LEVEL, 4, 1, 4095u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        while buf.len() < bl_off as usize {
            buf.push(0);
        }
        for &(num, den) in &[(258u32, 4u32), (257, 4), (259, 4), (258, 4)] {
            buf.extend_from_slice(&num.to_le_bytes());
            buf.extend_from_slice(&den.to_le_bytes());
        }

        let (meta, layout) = parse_dng_with_layout(&buf).expect("parse Samsung-style chained IFD");
        assert!(meta.subifd_routed);
        assert_eq!(meta.main_width, 16);
        assert_eq!(meta.main_height, 12);
        assert_eq!(layout.black_levels.len(), 4);
        assert!((layout.black_levels[1] - 64.25).abs() < 1e-12);
        assert!((meta.black_level - 64.5).abs() < 1e-12);
        assert_eq!(meta.cfa_pattern, Some(CfaPattern::Gbrg));
    }

    // ------------------------------------------------------------------
    // Minimal synthetic TIFF/DNG writer + DNG 1.7.1 conformance regressions.
    // ------------------------------------------------------------------

    struct TinyDng {
        width: u32,
        height: u32,
        bps: u16,
        sample_format: u16,
        photometric: u16,
        spp: u16,
        compression: u16,
        cfa: [u8; 4],
        black: Vec<u32>,
        black_rational: Vec<(u32, u32)>,
        black_repeat: (u16, u16),
        delta_h: Vec<(i32, i32)>,
        delta_v: Vec<(i32, i32)>,
        white: Option<u32>,
        active: Option<[u32; 4]>,
        row_if: u16,
        col_if: u16,
        op1: Vec<u8>,
        op2: Vec<u8>,
        op3: Vec<u8>,
        strip: Option<Vec<u8>>,
        tiles: Option<(u32, u32, Vec<Vec<u8>>)>,
    }

    impl TinyDng {
        fn new(width: u32, height: u32, photometric: u16, spp: u16) -> Self {
            Self {
                width,
                height,
                bps: 16,
                sample_format: 1,
                photometric,
                spp,
                compression: COMPRESSION_UNCOMPRESSED,
                cfa: [0, 1, 1, 2],
                black: Vec::new(),
                black_rational: Vec::new(),
                black_repeat: (1, 1),
                delta_h: Vec::new(),
                delta_v: Vec::new(),
                white: None,
                active: None,
                row_if: 1,
                col_if: 1,
                op1: Vec::new(),
                op2: Vec::new(),
                op3: Vec::new(),
                strip: None,
                tiles: None,
            }
        }
    }

    const TINY_EXTRA_OFF: usize = 2048;
    const TINY_PIX_OFF: usize = 16384;

    fn build_tiny_dng(spec: &TinyDng) -> Vec<u8> {
        assert!(spec.strip.is_some() ^ spec.tiles.is_some());
        let mut tags: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();
        let mut extra: Vec<u8> = Vec::new();
        fn add(
            tags: &mut Vec<(u16, u16, u32, [u8; 4])>,
            extra: &mut Vec<u8>,
            tag: u16,
            typ: u16,
            count: u32,
            payload: &[u8],
        ) {
            let mut inline = [0u8; 4];
            if payload.len() <= 4 {
                inline[..payload.len()].copy_from_slice(payload);
            } else {
                while !extra.len().is_multiple_of(2) {
                    extra.push(0);
                }
                let off = (TINY_EXTRA_OFF + extra.len()) as u32;
                inline.copy_from_slice(&off.to_le_bytes());
                extra.extend_from_slice(payload);
            }
            tags.push((tag, typ, count, inline));
        }

        add(
            &mut tags,
            &mut extra,
            TAG_IMAGE_WIDTH,
            4,
            1,
            &spec.width.to_le_bytes(),
        );
        add(
            &mut tags,
            &mut extra,
            TAG_IMAGE_LENGTH,
            4,
            1,
            &spec.height.to_le_bytes(),
        );
        add(
            &mut tags,
            &mut extra,
            TAG_BITS_PER_SAMPLE,
            3,
            1,
            &spec.bps.to_le_bytes(),
        );
        add(
            &mut tags,
            &mut extra,
            TAG_COMPRESSION,
            3,
            1,
            &spec.compression.to_le_bytes(),
        );
        add(
            &mut tags,
            &mut extra,
            TAG_PHOTOMETRIC,
            3,
            1,
            &spec.photometric.to_le_bytes(),
        );
        add(
            &mut tags,
            &mut extra,
            TAG_SAMPLES_PER_PIXEL,
            3,
            1,
            &spec.spp.to_le_bytes(),
        );
        add(
            &mut tags,
            &mut extra,
            TAG_SAMPLE_FORMAT,
            3,
            1,
            &spec.sample_format.to_le_bytes(),
        );
        add(&mut tags, &mut extra, TAG_DNG_VERSION, 1, 4, &[1, 7, 1, 0]);
        if spec.photometric == PHOTOMETRIC_CFA {
            add(&mut tags, &mut extra, TAG_CFA_PATTERN, 1, 4, &spec.cfa);
        }
        if !spec.black.is_empty() {
            let mut p = Vec::new();
            for v in &spec.black {
                p.extend_from_slice(&v.to_le_bytes());
            }
            add(
                &mut tags,
                &mut extra,
                TAG_BLACK_LEVEL,
                4,
                spec.black.len() as u32,
                &p,
            );
            let mut p = Vec::new();
            p.extend_from_slice(&spec.black_repeat.0.to_le_bytes());
            p.extend_from_slice(&spec.black_repeat.1.to_le_bytes());
            add(&mut tags, &mut extra, TAG_BLACK_LEVEL_REPEAT_DIM, 3, 2, &p);
        }
        if !spec.black_rational.is_empty() {
            assert!(
                spec.black.is_empty(),
                "TinyDng supports one encoded BlackLevel tag, not both representations"
            );
            let mut p = Vec::new();
            for &(num, den) in &spec.black_rational {
                p.extend_from_slice(&num.to_le_bytes());
                p.extend_from_slice(&den.to_le_bytes());
            }
            add(
                &mut tags,
                &mut extra,
                TAG_BLACK_LEVEL,
                5,
                spec.black_rational.len() as u32,
                &p,
            );
            let mut p = Vec::new();
            p.extend_from_slice(&spec.black_repeat.0.to_le_bytes());
            p.extend_from_slice(&spec.black_repeat.1.to_le_bytes());
            add(&mut tags, &mut extra, TAG_BLACK_LEVEL_REPEAT_DIM, 3, 2, &p);
        }
        for (tag, table) in [
            (TAG_BLACK_LEVEL_DELTA_H, &spec.delta_h),
            (TAG_BLACK_LEVEL_DELTA_V, &spec.delta_v),
        ] {
            if !table.is_empty() {
                let mut p = Vec::new();
                for &(num, den) in table {
                    p.extend_from_slice(&num.to_le_bytes());
                    p.extend_from_slice(&den.to_le_bytes());
                }
                add(&mut tags, &mut extra, tag, 10, table.len() as u32, &p);
            }
        }
        if let Some(white) = spec.white {
            add(
                &mut tags,
                &mut extra,
                TAG_WHITE_LEVEL,
                4,
                1,
                &white.to_le_bytes(),
            );
        }
        if let Some(active) = spec.active {
            let mut p = Vec::new();
            for v in active {
                p.extend_from_slice(&v.to_le_bytes());
            }
            add(&mut tags, &mut extra, TAG_ACTIVE_AREA, 4, 4, &p);
        }
        if spec.row_if > 1 {
            add(
                &mut tags,
                &mut extra,
                TAG_ROW_INTERLEAVE_FACTOR,
                3,
                1,
                &spec.row_if.to_le_bytes(),
            );
        }
        if spec.col_if > 1 {
            add(
                &mut tags,
                &mut extra,
                TAG_COLUMN_INTERLEAVE_FACTOR,
                3,
                1,
                &spec.col_if.to_le_bytes(),
            );
        }
        for (tag, blob) in [
            (TAG_OPCODE_LIST_1, &spec.op1),
            (TAG_OPCODE_LIST_2, &spec.op2),
            (TAG_OPCODE_LIST_3, &spec.op3),
        ] {
            if !blob.is_empty() {
                add(&mut tags, &mut extra, tag, 7, blob.len() as u32, blob);
            }
        }

        let pixel_blob: Vec<u8> = if let Some(strip) = &spec.strip {
            add(
                &mut tags,
                &mut extra,
                TAG_STRIP_OFFSETS,
                4,
                1,
                &(TINY_PIX_OFF as u32).to_le_bytes(),
            );
            add(
                &mut tags,
                &mut extra,
                TAG_ROWS_PER_STRIP,
                4,
                1,
                &spec.height.to_le_bytes(),
            );
            add(
                &mut tags,
                &mut extra,
                TAG_STRIP_BYTE_COUNTS,
                4,
                1,
                &(strip.len() as u32).to_le_bytes(),
            );
            strip.clone()
        } else {
            let (tw, th, tiles) = spec.tiles.as_ref().expect("tiles present");
            add(
                &mut tags,
                &mut extra,
                TAG_TILE_WIDTH,
                4,
                1,
                &tw.to_le_bytes(),
            );
            add(
                &mut tags,
                &mut extra,
                TAG_TILE_LENGTH,
                4,
                1,
                &th.to_le_bytes(),
            );
            let mut offsets = Vec::new();
            let mut counts = Vec::new();
            let mut cursor = TINY_PIX_OFF;
            for tile in tiles {
                offsets.push(cursor as u32);
                counts.push(tile.len() as u32);
                cursor += tile.len();
            }
            let mut p = Vec::new();
            for v in &offsets {
                p.extend_from_slice(&v.to_le_bytes());
            }
            add(
                &mut tags,
                &mut extra,
                TAG_TILE_OFFSETS,
                4,
                offsets.len() as u32,
                &p,
            );
            let mut p = Vec::new();
            for v in &counts {
                p.extend_from_slice(&v.to_le_bytes());
            }
            add(
                &mut tags,
                &mut extra,
                TAG_TILE_BYTE_COUNTS,
                4,
                counts.len() as u32,
                &p,
            );
            tiles.concat()
        };

        tags.sort_by_key(|t| t.0);
        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(tags.len() as u16).to_le_bytes());
        for (tag, typ, count, inline) in &tags {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&typ.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(inline);
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        assert!(out.len() <= TINY_EXTRA_OFF);
        out.resize(TINY_EXTRA_OFF, 0);
        out.extend_from_slice(&extra);
        assert!(out.len() <= TINY_PIX_OFF);
        out.resize(TINY_PIX_OFF, 0);
        out.extend_from_slice(&pixel_blob);
        out
    }

    fn dng_opcode_list(items: &[(u32, Vec<u8>)]) -> Vec<u8> {
        let mut out = (items.len() as u32).to_be_bytes().to_vec();
        for (id, params) in items {
            out.extend_from_slice(&id.to_be_bytes());
            out.extend_from_slice(&0x0103_0000u32.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes());
            out.extend_from_slice(&(params.len() as u32).to_be_bytes());
            out.extend_from_slice(params);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn gain_map_params(
        top: u32,
        left: u32,
        bottom: u32,
        right: u32,
        plane: u32,
        planes: u32,
        row_pitch: u32,
        col_pitch: u32,
        points_v: u32,
        points_h: u32,
        spacing_v: f64,
        spacing_h: f64,
        origin_v: f64,
        origin_h: f64,
        map_planes: u32,
        gains: &[f32],
    ) -> Vec<u8> {
        let mut p = Vec::new();
        for v in [
            top, left, bottom, right, plane, planes, row_pitch, col_pitch, points_v, points_h,
        ] {
            p.extend_from_slice(&v.to_be_bytes());
        }
        for v in [spacing_v, spacing_h, origin_v, origin_h] {
            p.extend_from_slice(&v.to_be_bytes());
        }
        p.extend_from_slice(&map_planes.to_be_bytes());
        for g in gains {
            p.extend_from_slice(&g.to_be_bytes());
        }
        p
    }

    fn le_u16(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn le_f32(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn be24_float(bits: &[u32]) -> Vec<u8> {
        bits.iter()
            .flat_map(|v| [(v >> 16) as u8, (v >> 8) as u8, *v as u8])
            .collect()
    }

    fn assert_rgb_matches(dec: &DecodedDngImage, expected: &[[f64; 3]], tol: f64) {
        assert_eq!(dec.rgb.len(), expected.len(), "pixel count mismatch");
        for (i, (got, want)) in dec.rgb.iter().zip(expected.iter()).enumerate() {
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() <= tol,
                    "px {i} ch {c}: got {} want {} (tol {tol})",
                    got[c],
                    want[c]
                );
            }
        }
    }

    #[test]
    fn dng_active_area_anchors_cfa_and_black_level_phase() {
        let mut spec = TinyDng::new(4, 4, PHOTOMETRIC_CFA, 1);
        spec.active = Some([1, 1, 3, 3]);
        spec.black_repeat = (2, 2);
        spec.black = vec![10, 20, 30, 40];
        spec.white = Some(1009);
        spec.strip = Some(le_u16(&[110u16; 16]));

        let dec = decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode ActiveArea DNG");
        assert_eq!((dec.width, dec.height), (2, 2));

        // BlackLevel pattern origin is the ActiveArea top-left (DNG 1.7.1 p.28), and the
        // rescale denominator uses the maximum black level for the plane (SDK MaxBlackLevel).
        let denom = 1009.0 - 40.0;
        let expected_cfa = vec![
            (110.0 - 10.0) / denom,
            (110.0 - 20.0) / denom,
            (110.0 - 30.0) / denom,
            (110.0 - 40.0) / denom,
        ];
        let expected = demosaic_malvar_he_cutler(&expected_cfa, 2, 2, CfaPattern::Rggb);
        assert_rgb_matches(&dec, &expected, 1e-12);
    }

    #[test]
    fn dng_black_level_repeat_3x3_and_deltas() {
        let (w, h) = (6usize, 6usize);
        let mut spec = TinyDng::new(w as u32, h as u32, PHOTOMETRIC_CFA, 1);
        spec.black_repeat = (3, 3);
        spec.black = vec![100, 102, 104, 106, 108, 110, 112, 114, 116];
        spec.delta_h = vec![(0, 1), (1, 1), (2, 1), (0, 1), (1, 1), (2, 1)];
        spec.delta_v = vec![(0, 1), (1, 1), (2, 1), (0, 1), (1, 1), (2, 1)];
        spec.white = Some(4000);
        spec.strip = Some(le_u16(&vec![1000u16; w * h]));

        let dec = decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode 3x3 black pattern");
        let max_black = 116.0 + 2.0 + 2.0;
        let mut expected_cfa = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let black =
                    f64::from(spec.black[(y % 3) * 3 + (x % 3)]) + (x % 3) as f64 + (y % 3) as f64;
                expected_cfa[y * w + x] = (1000.0 - black) / (4000.0 - max_black);
            }
        }
        let expected = demosaic_malvar_he_cutler(&expected_cfa, w, h, CfaPattern::Rggb);
        assert_rgb_matches(&dec, &expected, 1e-12);
    }

    #[test]
    fn dng_truncated_opcode_list_is_refused_not_silently_partial() {
        // A list declaring more opcodes than the payload carries is truncated. The
        // parameter-payload arm already refuses; the header arm must refuse too instead of
        // applying a partial calibration list as if it were complete.
        let params = gain_map_params(0, 0, 2, 2, 0, 1, 1, 1, 1, 1, 1.0, 1.0, 0.0, 0.0, 1, &[1.0]);
        let mut blob = dng_opcode_list(&[(OPCODE_GAIN_MAP, params)]);
        blob[0..4].copy_from_slice(&2u32.to_be_bytes());
        let err = parse_opcode_list(&blob).expect_err("a truncated opcode list must be refused");
        assert!(
            err.to_string().contains("truncated DNG opcode list"),
            "unexpected error for the truncated opcode list: {err}"
        );

        // The same list with its true count still parses.
        let full = dng_opcode_list(&[(
            OPCODE_GAIN_MAP,
            gain_map_params(0, 0, 2, 2, 0, 1, 1, 1, 1, 1, 1.0, 1.0, 0.0, 0.0, 1, &[1.0]),
        )]);
        assert_eq!(
            parse_opcode_list(&full).expect("parse complete list").len(),
            1
        );
    }

    #[test]
    fn dng_corrupt_header_is_refused_before_allocating_the_declared_grid() {
        fn patch_ifd0_u32(buf: &mut [u8], tag: u16, value: u32) {
            let ifd = u32::from_le_bytes(buf[4..8].try_into().unwrap()) as usize;
            let n = u16::from_le_bytes(buf[ifd..ifd + 2].try_into().unwrap()) as usize;
            for i in 0..n {
                let e = ifd + 2 + i * 12;
                if u16::from_le_bytes(buf[e..e + 2].try_into().unwrap()) == tag {
                    assert_eq!(u16::from_le_bytes(buf[e + 2..e + 4].try_into().unwrap()), 4);
                    buf[e + 8..e + 12].copy_from_slice(&value.to_le_bytes());
                    return;
                }
            }
            panic!("tag {tag} not present in IFD0");
        }
        // A 4x4 file whose header declares 1000x1000: 1e6 samples cannot fit the ~16 KiB
        // payload (at least one bit per sample). The pre-fix code allocated the declared
        // grid before looking at a single strip byte.
        let mut spec = TinyDng::new(4, 4, PHOTOMETRIC_LINEAR_RAW, 1);
        spec.strip = Some(le_u16(&[500u16; 16]));
        let mut bytes = build_tiny_dng(&spec);
        patch_ifd0_u32(&mut bytes, TAG_IMAGE_WIDTH, 1000);
        patch_ifd0_u32(&mut bytes, TAG_IMAGE_LENGTH, 1000);
        let err = decode_dng_bytes(&bytes)
            .expect_err("a corrupt header declaring 1e6 samples must be refused");
        assert!(
            err.to_string().contains("declares") && err.to_string().contains("samples"),
            "unexpected error for the oversized declared grid: {err}"
        );

        // The bound itself: uncompressed and Lossless-JPEG payloads need at least one bit
        // per sample; JPEG-XL is exempt (a flat frame compresses below that).
        assert!(declared_samples_fit_payload(
            COMPRESSION_UNCOMPRESSED,
            64,
            8
        ));
        assert!(!declared_samples_fit_payload(
            COMPRESSION_UNCOMPRESSED,
            65,
            8
        ));
        assert!(!declared_samples_fit_payload(
            COMPRESSION_LOSSLESS_JPEG,
            1_000_000,
            16_384
        ));
        assert!(declared_samples_fit_payload(
            COMPRESSION_JPEG_XL,
            1_000_000,
            16
        ));
    }

    /// JPEG-XL has no one-bit-per-sample lower bound, so a hostile header can declare a grid
    /// no allocator can satisfy. The pre-fix code built the whole `f64` grid infallibly and
    /// aborted the process; it must now be a clean decode error.
    /// `ABRAS_SABOTAGE_DNG_RAW_ALLOC=1` restores the infallible allocation and this test goes
    /// red (capacity overflow) before any memory is committed.
    #[test]
    fn dng_unallocatable_jxl_declared_grid_is_refused() {
        let mut spec = TinyDng::new(u32::MAX, u32::MAX, PHOTOMETRIC_LINEAR_RAW, 1);
        spec.compression = COMPRESSION_JPEG_XL;
        spec.strip = Some(vec![0u8; 8]);
        let bytes = build_tiny_dng(&spec);
        let err =
            decode_dng_bytes(&bytes).expect_err("an unallocatable declared grid must be refused");
        assert!(
            err.to_string().contains("cannot be allocated"),
            "unexpected error for the unallocatable declared grid: {err}"
        );
    }

    /// `TileWidth`/`TileLength` are untrusted u32 tags independent of the image dimensions, so
    /// their sample product must be checked before it reaches an allocation or index
    /// calculation. `ABRAS_SABOTAGE_DNG_BLOCK_OVERFLOW=1` restores the unchecked product: the
    /// debug run panics on the multiply, the release run wraps and is rejected with a
    /// different error — either way this test goes red.
    #[test]
    fn dng_uncompressed_tile_sample_count_overflow_is_refused() {
        let mut spec = TinyDng::new(4, 4, PHOTOMETRIC_LINEAR_RAW, 3);
        spec.tiles = Some((u32::MAX, u32::MAX, vec![vec![0u8; 8]]));
        let bytes = build_tiny_dng(&spec);
        let err = decode_dng_bytes(&bytes)
            .expect_err("a tile whose sample count overflows usize must be refused");
        assert!(
            err.to_string().contains("overflows usize"),
            "unexpected error for the overflowing tile: {err}"
        );
    }

    /// The PNG raw-profile text header declares its byte length as an untrusted decimal.
    /// Capacity must be bounded by the hex digits actually present, never by that decimal.
    /// `ABRAS_SABOTAGE_PNG_RAW_PROFILE_UNBOUNDED=1` restores the unbounded capacity and this
    /// test goes red; the red leg asserts on the helper decision and never allocates the
    /// declared length.
    #[test]
    fn png_raw_profile_text_length_is_bounded_by_payload() {
        assert_eq!(raw_profile_capacity(2, b"4142"), Some(2));
        assert_eq!(raw_profile_capacity(2, b"41 42"), Some(2));
        assert_eq!(raw_profile_capacity(3, b"4142"), None);
        assert_eq!(raw_profile_capacity(usize::MAX, b"00"), None);
        assert_eq!(raw_profile_capacity(0, b"00"), None);

        assert_eq!(
            decode_raw_profile_text(b"\nexif\n2\n4142").as_deref(),
            Some(&b"AB"[..])
        );
        assert_eq!(decode_raw_profile_text(b"\nexif\n1000\n4142"), None);
    }

    #[test]
    fn dng_opcode_order_clipping_and_distinct_lists() {
        // Two GainMaps in one list are applied in file order, with the 0..1 logical-range
        // clip between them: 0.6 * 2 -> clip 1.0, then * 0.5 -> 0.5 (not 0.6).
        let mut spec = TinyDng::new(2, 2, PHOTOMETRIC_LINEAR_RAW, 3);
        spec.bps = 8;
        spec.white = Some(200);
        spec.strip = Some(vec![120u8; 12]);
        spec.op2 = dng_opcode_list(&[
            (
                OPCODE_GAIN_MAP,
                gain_map_params(
                    0,
                    0,
                    2,
                    2,
                    0,
                    3,
                    1,
                    1,
                    1,
                    1,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    3,
                    &[2.0, 2.0, 2.0],
                ),
            ),
            (
                OPCODE_GAIN_MAP,
                gain_map_params(
                    0,
                    0,
                    2,
                    2,
                    0,
                    3,
                    1,
                    1,
                    1,
                    1,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    3,
                    &[0.5, 0.5, 0.5],
                ),
            ),
        ]);
        let dec = decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode ordered opcode list");
        for px in &dec.rgb {
            for &v in px {
                assert!((v - 0.5).abs() < 1e-12, "expected 0.5, got {v}");
            }
        }

        // OpcodeList1 runs on raw integer data and clips to 0..255 for 8-bit: 200 * 2 -> 255,
        // then normalization divides by WhiteLevel 200 => 1.275. An implementation that
        // applies List1 after normalization would produce 2.0 (or 1.0 after a List2 clip).
        let mut spec1 = TinyDng::new(2, 2, PHOTOMETRIC_LINEAR_RAW, 3);
        spec1.bps = 8;
        spec1.white = Some(200);
        spec1.strip = Some(vec![200u8; 12]);
        spec1.op1 = dng_opcode_list(&[(
            OPCODE_GAIN_MAP,
            gain_map_params(
                0,
                0,
                2,
                2,
                0,
                3,
                1,
                1,
                1,
                1,
                1.0,
                1.0,
                0.0,
                0.0,
                3,
                &[2.0, 2.0, 2.0],
            ),
        )]);
        let dec1 = decode_dng_bytes(&build_tiny_dng(&spec1)).expect("decode List1 DNG");
        for px in &dec1.rgb {
            for &v in px {
                assert!(
                    (v - 1.275).abs() < 1e-12,
                    "List1 must clip raw 8-bit to 255 before normalization, got {v}"
                );
            }
        }
    }

    #[test]
    fn dng_gain_map_honors_area_plane_pitch_map_geometry() {
        let (w, h) = (5u32, 5u32);
        let mut spec = TinyDng::new(w, h, PHOTOMETRIC_LINEAR_RAW, 3);
        spec.bps = 8;
        spec.white = Some(200);
        let mut pixels = Vec::new();
        for _ in 0..(w * h) {
            pixels.extend_from_slice(&[50u8, 100u8, 150u8]);
        }
        spec.strip = Some(pixels);
        // Area [Top=1,Left=1,Bottom=4,Right=4), plane 1 only, every other row/column,
        // horizontal 2-point map at origin 0.25 with spacing 0.5.
        spec.op2 = dng_opcode_list(&[(
            OPCODE_GAIN_MAP,
            gain_map_params(
                1,
                1,
                4,
                4,
                1,
                1,
                2,
                2,
                1,
                2,
                1.0,
                0.5,
                0.0,
                0.25,
                1,
                &[1.0, 3.0],
            ),
        )]);
        let dec = decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode GainMap geometry");
        for y in 0..h as usize {
            for x in 0..w as usize {
                let px = dec.rgb[y * w as usize + x];
                assert!((px[0] - 0.25).abs() < 1e-12, "R modified at ({x},{y})");
                assert!((px[2] - 0.75).abs() < 1e-12, "B modified at ({x},{y})");
                let on_grid = (1..4).contains(&x)
                    && (1..4).contains(&y)
                    && (x - 1) % 2 == 0
                    && (y - 1) % 2 == 0;
                let want_g = if on_grid {
                    let u = (x as f64 + 0.5) / 5.0;
                    let fx = ((u - 0.25) / 0.5).clamp(0.0, 1.0);
                    (0.5 * (1.0 + fx * 2.0)).min(1.0)
                } else {
                    0.5
                };
                assert!(
                    (px[1] - want_g).abs() < 1e-12,
                    "G at ({x},{y}): got {} want {want_g}",
                    px[1]
                );
            }
        }
    }

    #[test]
    fn dng_gain_map_len_bounds_allocation_by_payload() {
        // 65536 x 65536 x 1 declared gains in a payload with zero bytes after the 76-byte
        // parameter block must not authorize a ~16 GiB allocation; the helper returns None.
        let (points_v, points_h, map_planes) = (65536u32, 65536u32, 1u32);
        let declared = (points_v as usize)
            .saturating_mul(points_h as usize)
            .saturating_mul(map_planes as usize);
        assert_eq!(declared, 1usize << 32);
        assert_eq!(gain_map_len(declared, GAIN_MAP_PARAM_LEN), None);

        // A well-formed 3x3 single-plane map: 9 gains, exactly 76 + 9 * 4 payload bytes.
        assert_eq!(gain_map_len(9, GAIN_MAP_PARAM_LEN + 9 * 4), Some(9));
        // One float short of the declaration is malformed, never silently truncated.
        assert_eq!(gain_map_len(9, GAIN_MAP_PARAM_LEN + 8 * 4), None);
        // Trailing payload bytes beyond the declared grid are tolerated.
        assert_eq!(gain_map_len(9, GAIN_MAP_PARAM_LEN + 16 * 4), Some(9));
        // A parameter block with no gains declares a zero-length grid.
        assert_eq!(gain_map_len(0, GAIN_MAP_PARAM_LEN), Some(0));
        // A truncated parameter block cannot carry any declaration.
        assert_eq!(gain_map_len(0, GAIN_MAP_PARAM_LEN - 1), None);
    }

    #[test]
    fn dng_gain_map_declared_grid_must_fit_payload() {
        // A 2x2 grid (4 gains) declared in the parameter block but only 2 floats present:
        // the opcode is malformed and is skipped as Unknown, never partially applied.
        let short = gain_map_params(
            0,
            0,
            4,
            4,
            0,
            1,
            1,
            1,
            2,
            2,
            1.0,
            1.0,
            0.0,
            0.0,
            1,
            &[2.0, 2.0],
        );
        let blob = dng_opcode_list(&[(OPCODE_GAIN_MAP, short)]);
        let parsed = parse_opcode_list(&blob).expect("parse malformed GainMap list");
        assert_eq!(parsed.len(), 1);
        match &parsed[0] {
            DngOpcode::Unknown { opcode_id, .. } => assert_eq!(*opcode_id, OPCODE_GAIN_MAP),
            other => panic!("expected the short GainMap to be skipped, got {other:?}"),
        }

        // The same declaration with its full gain vector parses as a GainMap.
        let full = gain_map_params(
            0,
            0,
            4,
            4,
            0,
            1,
            1,
            1,
            2,
            2,
            1.0,
            1.0,
            0.0,
            0.0,
            1,
            &[2.0, 2.0, 0.5, 0.5],
        );
        let blob = dng_opcode_list(&[(OPCODE_GAIN_MAP, full)]);
        let parsed = parse_opcode_list(&blob).expect("parse GainMap list");
        assert!(matches!(parsed[0], DngOpcode::GainMap(_)));
    }

    #[test]
    fn dng_gain_map_eval_pixel_indexes_gain_channel_relative_to_plane() {
        // Opcode Plane=1, Planes=2: absolute planes 1 and 2 address gain-map channels 0 and 1,
        // not 1 and 1. A one-point map makes interpolation irrelevant, so the sampled gain is
        // exactly the selected channel.
        let gm = GainMapOpcode {
            top: 0,
            left: 0,
            bottom: 2,
            right: 2,
            plane: 1,
            planes: 2,
            row_pitch: 1,
            col_pitch: 1,
            map_points_v: 1,
            map_points_h: 1,
            map_spacing_v: 1.0,
            map_spacing_h: 1.0,
            map_origin_v: 0.0,
            map_origin_h: 0.0,
            map_planes: 2,
            gains: vec![10.0, 20.0],
        };
        let bounds = DngImageBounds {
            top: 0.0,
            left: 0.0,
            width: 2.0,
            height: 2.0,
        };
        assert_eq!(gm.eval_pixel(0.0, 0.0, 0, &bounds), None);
        assert_eq!(gm.eval_pixel(0.0, 0.0, 3, &bounds), None);
        let ch0 = gm
            .eval_pixel(0.0, 0.0, 1, &bounds)
            .expect("plane 1 in range");
        let ch1 = gm
            .eval_pixel(1.0, 1.0, 2, &bounds)
            .expect("plane 2 in range");
        assert!(
            (ch0 - 10.0).abs() < 1e-12,
            "plane 1 must use map channel 0, got {ch0}"
        );
        assert!(
            (ch1 - 20.0).abs() < 1e-12,
            "plane 2 must use map channel 1, got {ch1}"
        );
    }

    #[test]
    fn dng_sample_format_float_is_not_integer_scaled() {
        // A 16-bit IEEE-float JXL DNG: the codestream's normalized samples are already the
        // floating-point values, and WhiteLevel=1 must not rescale them by 2^16-1.
        let mut spec = TinyDng::new(4, 4, PHOTOMETRIC_LINEAR_RAW, 1);
        spec.bps = 16;
        spec.sample_format = 3;
        spec.white = Some(1);
        spec.compression = COMPRESSION_JPEG_XL;
        spec.strip = Some(TF16.to_vec());
        let dec = decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode float JXL DNG");
        let want = 16384.0 / 65535.0;
        for (i, px) in dec.rgb.iter().enumerate() {
            for (c, v) in px.iter().enumerate() {
                assert!(
                    (v - want).abs() < 2e-5,
                    "float JXL px {i} ch {c}: got {v}, want {want}"
                );
                assert!(*v < 1.0, "float JXL must not be scaled by 65535, got {v}");
            }
        }

        // Uncompressed 32-bit float samples.
        let mut fspec = TinyDng::new(2, 2, PHOTOMETRIC_LINEAR_RAW, 3);
        fspec.bps = 32;
        fspec.sample_format = 3;
        fspec.strip = Some(le_f32(&[
            0.25, 0.5, 0.75, 0.25, 0.5, 0.75, 0.25, 0.5, 0.75, 0.25, 0.5, 0.75,
        ]));
        let fdec = decode_dng_bytes(&build_tiny_dng(&fspec)).expect("decode float32 DNG");
        for px in &fdec.rgb {
            assert!((px[0] - 0.25).abs() < 1e-12);
            assert!((px[1] - 0.5).abs() < 1e-12);
            assert!((px[2] - 0.75).abs() < 1e-12);
        }

        // Uncompressed 24-bit float (1 sign / 7 exponent biased by 64 / 16 mantissa bits).
        let mut f24 = TinyDng::new(2, 2, PHOTOMETRIC_LINEAR_RAW, 1);
        f24.bps = 24;
        f24.sample_format = 3;
        f24.strip = Some(be24_float(&[0x40_0000, 0x40_8000, 0x41_0000, 0x40_0000]));
        let d24 = decode_dng_bytes(&build_tiny_dng(&f24)).expect("decode float24 DNG");
        assert!((d24.rgb[0][0] - 1.0).abs() < 1e-12);
        assert!((d24.rgb[1][0] - 1.5).abs() < 1e-12);
        assert!((d24.rgb[2][0] - 2.0).abs() < 1e-12);

        assert_eq!(half_to_f32(0x3C00), 1.0);
        assert_eq!(half_to_f32(0x3800), 0.5);
        assert_eq!(half_to_f32(0xC000), -2.0);
        assert_eq!(float24_to_f32(0x41_0000), 2.0);
    }

    #[test]
    fn dng_jxl_component_count_must_match_samples_per_pixel() {
        // TF16 is a single-channel (grayscale) JXL codestream. Wrapping it in a 3-spp
        // LinearRaw DNG must be refused: replicating channel 0 into G and B would silently
        // reinterpret a grayscale frame as colour, the same hole the Lossless-JPEG path
        // closes by requiring `jc == spp`.
        let mut spec = TinyDng::new(4, 4, PHOTOMETRIC_LINEAR_RAW, 3);
        spec.bps = 16;
        spec.sample_format = 3;
        spec.white = Some(1);
        spec.compression = COMPRESSION_JPEG_XL;
        spec.strip = Some(TF16.to_vec());
        let err = decode_dng_bytes(&build_tiny_dng(&spec))
            .expect_err("a 1-channel JXL in a 3-spp DNG must be refused");
        assert!(
            err.to_string().contains("channels"),
            "unexpected error for the JXL component mismatch: {err}"
        );
    }

    #[test]
    fn dng_float_black_subtraction_uses_scaled_denominator() {
        // Scene-referred float DNG: WhiteLevel 1.0 and BlackLevel 0.5. The rescale
        // denominator is WhiteLevel - BlackLevel = 0.5, not the integer minimum of 1.0.
        let mut spec = TinyDng::new(2, 2, PHOTOMETRIC_LINEAR_RAW, 1);
        spec.bps = 32;
        spec.sample_format = 3;
        spec.white = Some(1);
        spec.black_rational = vec![(1, 2)];
        spec.strip = Some(le_f32(&[2.0, 0.5, 1.0, 0.25]));
        let dec =
            decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode float DNG with BlackLevel");
        let want = [3.0, 0.0, 1.0, 0.0];
        for (i, (px, &w)) in dec.rgb.iter().zip(want.iter()).enumerate() {
            assert!(
                (px[0] - w).abs() < 1e-12,
                "float px {i}: got {} want {w} ((raw - 0.5) / (1.0 - 0.5))",
                px[0]
            );
        }
    }

    #[test]
    fn dng_float_opcode_lists_do_not_clip_scene_referred_hdr() {
        // OpcodeList2/3 clip to 0..1 for integer images only. A scene-referred float pixel of
        // 2.0 must survive unity-gain opcodes in both lists; the old clip collapsed it to 1.0.
        // BlackLevel is 0 here so this isolates the opcode clip from the float denominator.
        let mut spec = TinyDng::new(2, 2, PHOTOMETRIC_LINEAR_RAW, 1);
        spec.bps = 32;
        spec.sample_format = 3;
        spec.white = Some(1);
        spec.strip = Some(le_f32(&[2.0, 2.0, 2.0, 2.0]));
        spec.op2 = dng_opcode_list(&[(
            OPCODE_GAIN_MAP,
            gain_map_params(0, 0, 2, 2, 0, 1, 1, 1, 1, 1, 1.0, 1.0, 0.0, 0.0, 1, &[1.0]),
        )]);
        let mut vignette = Vec::new();
        // k[0..5] = 0 -> gain 1; centre at (0.5, 0.5).
        for v in [0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5] {
            vignette.extend_from_slice(&v.to_be_bytes());
        }
        spec.op3 = dng_opcode_list(&[(OPCODE_FIX_VIGNETTE_RADIAL, vignette)]);
        let dec = decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode float HDR DNG");
        for (i, px) in dec.rgb.iter().enumerate() {
            assert!(
                (px[0] - 2.0).abs() < 1e-12,
                "float HDR px {i}: got {} want 2.0 — List2/3 must not clip float to 0..1",
                px[0]
            );
        }
    }

    // Fixtures generated with libjxl `cjxl -d 0`: 3x2 and 8x2 / 3x8 / 8x8 grayscale tiles
    // used by the tiled-JXL edge/interleave regression below.
    const EDGE_T11: &[u8] = &[
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0xce,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x08, 0x40, 0xfc, 0x00, 0xc5, 0x85, 0x08, 0x02, 0x01,
        0x00, 0xe0, 0x02, 0x4b, 0x18, 0x9b, 0x9c, 0x71, 0x84, 0x03, 0x38, 0x80, 0x03, 0x38, 0x20,
        0x4a, 0xc0, 0x39, 0x05, 0x01, 0x00, 0x20, 0x44, 0x80, 0x08, 0x10, 0x01, 0x22, 0x40, 0x84,
        0xff, 0xff, 0x3f, 0xf8, 0xff, 0xff, 0xa2, 0x3e, 0xc6, 0x18, 0x73, 0xae, 0xb5, 0xf7, 0xde,
        0xe7, 0x9c, 0x73, 0x0e, 0x01, 0x45, 0x44, 0x44, 0x44, 0x44, 0x64, 0x66, 0x66, 0xde, 0xf7,
        0x7e, 0x55, 0x55, 0x55, 0x15, 0xfc, 0xff, 0xff, 0xc1, 0xff, 0xff, 0x17, 0xf5, 0x31, 0xc6,
        0x98, 0x73, 0xad, 0xbd, 0xf7, 0x3e, 0xe7, 0x9c, 0x73, 0x08, 0x28, 0x22, 0x22, 0x22, 0x22,
        0x22, 0x33, 0x33, 0xf3, 0xbe, 0xf7, 0xab, 0xaa, 0xaa, 0xaa, 0xe0, 0xff, 0xff, 0x0f, 0xfe,
        0xff, 0xbf, 0xa8, 0x8f, 0x31, 0xc6, 0x9c, 0x6b, 0xed, 0xbd, 0xf7, 0x39, 0xe7, 0x9c, 0x43,
        0x40, 0x11, 0x11, 0x11, 0x11, 0x11, 0x99, 0x99, 0x99, 0xf7, 0xbd, 0x5f, 0x55, 0x55, 0x55,
        0x05, 0xff, 0xff, 0x7f, 0xf0, 0xff, 0xff, 0x45, 0x7d, 0x8c, 0x31, 0xe6, 0x5c, 0x6b, 0xef,
        0xbd, 0xcf, 0x39, 0xe7, 0x1c, 0x02, 0x8a, 0x88, 0x88, 0x88, 0x88, 0xc8, 0xcc, 0xcc, 0xbc,
        0xef, 0xfd, 0xaa, 0xaa, 0xaa, 0xaa, 0x79, 0x41, 0xff, 0x01, 0xf4, 0x1f, 0x40, 0xff, 0x05,
        0xdc, 0x7d, 0x00, 0xfd, 0x07, 0xd0, 0x03,
    ];
    const EDGE_T10: &[u8] = &[
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0xc9,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x38, 0x00, 0x04, 0xe0, 0x07, 0x28, 0x2e, 0x04, 0x08,
        0x02, 0x01, 0x00, 0xc4, 0x02, 0x4b, 0x18, 0x9b, 0x9c, 0x71, 0x84, 0x03, 0x38, 0x80, 0x03,
        0x38, 0x20, 0x4a, 0xc0, 0x39, 0x05, 0x01, 0x00, 0x20, 0x44, 0x80, 0x08, 0x10, 0x01, 0x22,
        0x40, 0x84, 0xff, 0xff, 0x3f, 0xf8, 0xff, 0xff, 0xa2, 0x3e, 0xc6, 0x18, 0x73, 0xae, 0xb5,
        0xf7, 0xde, 0xe7, 0x9c, 0x73, 0x0e, 0x01, 0x45, 0x44, 0x44, 0x44, 0x44, 0x64, 0x66, 0x66,
        0xde, 0xf7, 0x7e, 0x55, 0x55, 0x55, 0x15, 0xfc, 0xff, 0xff, 0xc1, 0xff, 0xff, 0x17, 0xf5,
        0x31, 0xc6, 0x98, 0x73, 0xad, 0xbd, 0xf7, 0x3e, 0xe7, 0x9c, 0x73, 0x08, 0x28, 0x22, 0x22,
        0x22, 0x22, 0x22, 0x33, 0x33, 0xf3, 0xbe, 0xf7, 0xab, 0xaa, 0xaa, 0xaa, 0xe0, 0xff, 0xff,
        0x0f, 0xfe, 0xff, 0xbf, 0xa8, 0x8f, 0x31, 0xc6, 0x9c, 0x6b, 0xed, 0xbd, 0xf7, 0x39, 0xe7,
        0x9c, 0x43, 0x40, 0x11, 0x11, 0x11, 0x11, 0x11, 0x99, 0x99, 0x99, 0xf7, 0xbd, 0x5f, 0x55,
        0x55, 0x55, 0x05, 0xff, 0xff, 0x7f, 0xf0, 0xff, 0xff, 0x45, 0x7d, 0x8c, 0x31, 0xe6, 0x5c,
        0x6b, 0xef, 0xbd, 0xcf, 0x39, 0xe7, 0x1c, 0x02, 0x8a, 0x88, 0x88, 0x88, 0x88, 0xc8, 0xcc,
        0xcc, 0xbc, 0xef, 0xfd, 0xaa, 0xaa, 0xaa, 0xaa, 0x79, 0x41, 0x0f, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00,
    ];
    const EDGE_T01: &[u8] = &[
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0xc6,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x08, 0x00, 0x0e, 0xe0, 0x07, 0x28, 0x2e, 0x04, 0x08,
        0x02, 0x01, 0x00, 0xb8, 0x02, 0x4b, 0x18, 0x9b, 0x9c, 0x71, 0x84, 0x03, 0x38, 0x80, 0x03,
        0x38, 0x20, 0x4a, 0xc0, 0x39, 0x05, 0x01, 0x00, 0x20, 0x44, 0x80, 0x08, 0x10, 0x01, 0x22,
        0x40, 0x84, 0xff, 0xff, 0x3f, 0xf8, 0xff, 0xff, 0xa2, 0x3e, 0xc6, 0x18, 0x73, 0xae, 0xb5,
        0xf7, 0xde, 0xe7, 0x9c, 0x73, 0x0e, 0x01, 0x45, 0x44, 0x44, 0x44, 0x44, 0x64, 0x66, 0x66,
        0xde, 0xf7, 0x7e, 0x55, 0x55, 0x55, 0x15, 0xfc, 0xff, 0xff, 0xc1, 0xff, 0xff, 0x17, 0xf5,
        0x31, 0xc6, 0x98, 0x73, 0xad, 0xbd, 0xf7, 0x3e, 0xe7, 0x9c, 0x73, 0x08, 0x28, 0x22, 0x22,
        0x22, 0x22, 0x22, 0x33, 0x33, 0xf3, 0xbe, 0xf7, 0xab, 0xaa, 0xaa, 0xaa, 0xe0, 0xff, 0xff,
        0x0f, 0xfe, 0xff, 0xbf, 0xa8, 0x8f, 0x31, 0xc6, 0x9c, 0x6b, 0xed, 0xbd, 0xf7, 0x39, 0xe7,
        0x9c, 0x43, 0x40, 0x11, 0x11, 0x11, 0x11, 0x11, 0x99, 0x99, 0x99, 0xf7, 0xbd, 0x5f, 0x55,
        0x55, 0x55, 0x05, 0xff, 0xff, 0x7f, 0xf0, 0xff, 0xff, 0x45, 0x7d, 0x8c, 0x31, 0xe6, 0x5c,
        0x6b, 0xef, 0xbd, 0xcf, 0x39, 0xe7, 0x1c, 0x02, 0x8a, 0x88, 0x88, 0x88, 0x88, 0xc8, 0xcc,
        0xcc, 0xbc, 0xef, 0xfd, 0xaa, 0xaa, 0xaa, 0xaa, 0x79, 0x41, 0x0f, 0x00, 0xf0, 0x4f,
    ];
    const EDGE_T00: &[u8] = &[
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0xc5,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x41, 0xf0, 0x03, 0x14, 0x17, 0x02, 0x08, 0x02, 0x01,
        0x00, 0xbc, 0x02, 0x4b, 0x18, 0x9b, 0x9c, 0x71, 0x84, 0x03, 0x38, 0x80, 0x03, 0x38, 0x20,
        0x4a, 0xc0, 0x39, 0x05, 0x01, 0x00, 0x20, 0x44, 0x80, 0x08, 0x10, 0x01, 0x22, 0x40, 0x84,
        0xff, 0xff, 0x3f, 0xf8, 0xff, 0xff, 0xa2, 0x3e, 0xc6, 0x18, 0x73, 0xae, 0xb5, 0xf7, 0xde,
        0xe7, 0x9c, 0x73, 0x0e, 0x01, 0x45, 0x44, 0x44, 0x44, 0x44, 0x64, 0x66, 0x66, 0xde, 0xf7,
        0x7e, 0x55, 0x55, 0x55, 0x15, 0xfc, 0xff, 0xff, 0xc1, 0xff, 0xff, 0x17, 0xf5, 0x31, 0xc6,
        0x98, 0x73, 0xad, 0xbd, 0xf7, 0x3e, 0xe7, 0x9c, 0x73, 0x08, 0x28, 0x22, 0x22, 0x22, 0x22,
        0x22, 0x33, 0x33, 0xf3, 0xbe, 0xf7, 0xab, 0xaa, 0xaa, 0xaa, 0xe0, 0xff, 0xff, 0x0f, 0xfe,
        0xff, 0xbf, 0xa8, 0x8f, 0x31, 0xc6, 0x9c, 0x6b, 0xed, 0xbd, 0xf7, 0x39, 0xe7, 0x9c, 0x43,
        0x40, 0x11, 0x11, 0x11, 0x11, 0x11, 0x99, 0x99, 0x99, 0xf7, 0xbd, 0x5f, 0x55, 0x55, 0x55,
        0x05, 0xff, 0xff, 0x7f, 0xf0, 0xff, 0xff, 0x45, 0x7d, 0x8c, 0x31, 0xe6, 0x5c, 0x6b, 0xef,
        0xbd, 0xcf, 0x39, 0xe7, 0x1c, 0x02, 0x8a, 0x88, 0x88, 0x88, 0x88, 0xc8, 0xcc, 0xcc, 0xbc,
        0xef, 0xfd, 0xaa, 0xaa, 0xaa, 0xaa, 0x79, 0x41, 0x0f, 0x00, 0xf0, 0x17, 0x04,
    ];
    const TF16: &[u8] = &[
        0x00, 0x00, 0x00, 0x0c, 0x4a, 0x58, 0x4c, 0x20, 0x0d, 0x0a, 0x87, 0x0a, 0x00, 0x00, 0x00,
        0x14, 0x66, 0x74, 0x79, 0x70, 0x6a, 0x78, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x00, 0x6a, 0x78,
        0x6c, 0x20, 0x00, 0x00, 0x00, 0x09, 0x6a, 0x78, 0x6c, 0x6c, 0x0a, 0x00, 0x00, 0x00, 0xc5,
        0x6a, 0x78, 0x6c, 0x63, 0xff, 0x0a, 0x18, 0x10, 0xfc, 0x00, 0xc5, 0x85, 0x08, 0x02, 0x01,
        0x00, 0xbc, 0x02, 0x4b, 0x18, 0x9b, 0x9c, 0x71, 0x84, 0x03, 0x38, 0x80, 0x03, 0x38, 0x20,
        0x4a, 0xc0, 0x39, 0x05, 0x01, 0x00, 0x20, 0x44, 0x80, 0x08, 0x10, 0x01, 0x22, 0x40, 0x84,
        0xff, 0xff, 0x3f, 0xf8, 0xff, 0xff, 0xa2, 0x3e, 0xc6, 0x18, 0x73, 0xae, 0xb5, 0xf7, 0xde,
        0xe7, 0x9c, 0x73, 0x0e, 0x01, 0x45, 0x44, 0x44, 0x44, 0x44, 0x64, 0x66, 0x66, 0xde, 0xf7,
        0x7e, 0x55, 0x55, 0x55, 0x15, 0xfc, 0xff, 0xff, 0xc1, 0xff, 0xff, 0x17, 0xf5, 0x31, 0xc6,
        0x98, 0x73, 0xad, 0xbd, 0xf7, 0x3e, 0xe7, 0x9c, 0x73, 0x08, 0x28, 0x22, 0x22, 0x22, 0x22,
        0x22, 0x33, 0x33, 0xf3, 0xbe, 0xf7, 0xab, 0xaa, 0xaa, 0xaa, 0xe0, 0xff, 0xff, 0x0f, 0xfe,
        0xff, 0xbf, 0xa8, 0x8f, 0x31, 0xc6, 0x9c, 0x6b, 0xed, 0xbd, 0xf7, 0x39, 0xe7, 0x9c, 0x43,
        0x40, 0x11, 0x11, 0x11, 0x11, 0x11, 0x99, 0x99, 0x99, 0xf7, 0xbd, 0x5f, 0x55, 0x55, 0x55,
        0x05, 0xff, 0xff, 0x7f, 0xf0, 0xff, 0xff, 0x45, 0x7d, 0x8c, 0x31, 0xe6, 0x5c, 0x6b, 0xef,
        0xbd, 0xcf, 0x39, 0xe7, 0x1c, 0x02, 0x8a, 0x88, 0x88, 0x88, 0x88, 0xc8, 0xcc, 0xcc, 0xbc,
        0xef, 0xfd, 0xaa, 0xaa, 0xaa, 0xaa, 0xf9, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn dng_tiled_jxl_edge_tiles_and_global_interleave() {
        // 11x10 image in 8x8 tiles: 8x8, 3x8, 8x2 and 3x2 codestreams. Stored samples are
        // globally row/column interleaved (2x2); the 3x2 edge tile holds distinct values so
        // both actual-edge-tile dimensions and whole-image de-interleaving are exercised.
        let mut spec = TinyDng::new(11, 10, PHOTOMETRIC_CFA, 1);
        spec.compression = COMPRESSION_JPEG_XL;
        spec.white = Some(65535);
        spec.row_if = 2;
        spec.col_if = 2;
        spec.tiles = Some((
            8,
            8,
            vec![
                EDGE_T00.to_vec(),
                EDGE_T10.to_vec(),
                EDGE_T01.to_vec(),
                EDGE_T11.to_vec(),
            ],
        ));
        let dec = decode_dng_bytes(&build_tiny_dng(&spec)).expect("decode tiled JXL DNG");
        assert_eq!((dec.width, dec.height), (11, 10));

        let mut expected_cfa = vec![1000.0 / 65535.0; 11 * 10];
        expected_cfa[7 * 11 + 7] = 5000.0 / 65535.0;
        expected_cfa[7 * 11 + 9] = 9000.0 / 65535.0;
        expected_cfa[9 * 11 + 5] = 13000.0 / 65535.0;
        expected_cfa[9 * 11 + 7] = 17000.0 / 65535.0;
        expected_cfa[9 * 11 + 9] = 21000.0 / 65535.0;
        let expected = demosaic_malvar_he_cutler(&expected_cfa, 11, 10, CfaPattern::Rggb);
        assert_rgb_matches(&dec, &expected, 5e-4);
    }

    /// Minimal little-endian TIFF with IFD0 (size + photometric + EXIF pointer) and an EXIF
    /// SubIFD carrying the focal tags. No pixel payload: the metadata parser needs none.
    // One optional parameter per EXIF tag keeps every call site a literal list of the tags it
    // cares about; a params struct would only move the same eight names into every test.
    #[allow(clippy::too_many_arguments)]
    fn build_exif_dng(
        width: u32,
        height: u32,
        focal_length: Option<f64>,
        focal_35mm: Option<u16>,
        x_res: Option<f64>,
        y_res: Option<f64>,
        unit: Option<u16>,
        orientation: Option<u16>,
    ) -> Vec<u8> {
        fn push_entry(dst: &mut Vec<u8>, tag: u16, typ: u16, count: u32, val: [u8; 4]) {
            dst.extend_from_slice(&tag.to_le_bytes());
            dst.extend_from_slice(&typ.to_le_bytes());
            dst.extend_from_slice(&count.to_le_bytes());
            dst.extend_from_slice(&val);
        }
        fn rat(v: f64) -> [u8; 8] {
            let (num, den) = if (v - v.round()).abs() < 1e-12 {
                (v.round() as u32, 1u32)
            } else {
                ((v * 1_000_000.0).round() as u32, 1_000_000u32)
            };
            let mut b = [0u8; 8];
            b[..4].copy_from_slice(&num.to_le_bytes());
            b[4..].copy_from_slice(&den.to_le_bytes());
            b
        }
        fn short_val(v: u16) -> [u8; 4] {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            b
        }

        // EXIF IFD entries; RATIONAL values point into the payload area after the IFD.
        let mut exif: Vec<(u16, u16, u32, [u8; 4])> = Vec::new();
        let mut rationals: Vec<(usize, [u8; 8])> = Vec::new();
        if let Some(f) = focal_length {
            let idx = exif.len();
            exif.push((TAG_FOCAL_LENGTH, 5, 1, [0; 4]));
            rationals.push((idx, rat(f)));
        }
        if let Some(r) = x_res {
            let idx = exif.len();
            exif.push((TAG_FOCAL_PLANE_X_RESOLUTION, 5, 1, [0; 4]));
            rationals.push((idx, rat(r)));
        }
        if let Some(r) = y_res {
            let idx = exif.len();
            exif.push((TAG_FOCAL_PLANE_Y_RESOLUTION, 5, 1, [0; 4]));
            rationals.push((idx, rat(r)));
        }
        if let Some(u) = unit {
            exif.push((TAG_FOCAL_PLANE_RESOLUTION_UNIT, 3, 1, short_val(u)));
        }
        if let Some(f) = focal_35mm {
            exif.push((TAG_FOCAL_LENGTH_35MM, 3, 1, short_val(f)));
        }
        exif.push((TAG_PIXEL_X_DIMENSION, 4, 1, width.to_le_bytes()));
        exif.push((TAG_PIXEL_Y_DIMENSION, 4, 1, height.to_le_bytes()));
        exif.push((TAG_SENSING_METHOD, 3, 1, short_val(2)));
        if let Some(o) = orientation {
            exif.push((TAG_ORIENTATION, 3, 1, short_val(o)));
        }

        let ifd0_off = 8u32;
        // IFD0: 2 + 4*12 + 4 bytes.
        let exif_off = ifd0_off + 2 + 4 * 12 + 4;
        let exif_ifd_size = 2 + 12 * exif.len() as u32 + 4;
        let mut payload = Vec::new();
        for (idx, bytes) in &rationals {
            let off = exif_off + exif_ifd_size + payload.len() as u32;
            exif[*idx].3 = off.to_le_bytes();
            payload.extend_from_slice(bytes);
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&ifd0_off.to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes());
        push_entry(&mut out, TAG_IMAGE_WIDTH, 4, 1, width.to_le_bytes());
        push_entry(&mut out, TAG_IMAGE_LENGTH, 4, 1, height.to_le_bytes());
        push_entry(&mut out, TAG_PHOTOMETRIC, 3, 1, short_val(PHOTOMETRIC_CFA));
        push_entry(&mut out, TAG_EXIF_IFD, 4, 1, exif_off.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        assert_eq!(out.len() as u32, exif_off);
        out.extend_from_slice(&(exif.len() as u16).to_le_bytes());
        for (tag, typ, count, val) in &exif {
            push_entry(&mut out, *tag, *typ, *count, *val);
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn exif_subifd_focal_metadata_drives_camera_intrinsics() {
        let buf = build_exif_dng(
            4000,
            3000,
            Some(4.2),
            Some(26),
            Some(4000.0),
            Some(3000.0),
            Some(2),
            None,
        );
        let m = parse_dng_bytes(&buf).expect("parse DNG with EXIF SubIFD 34665");
        assert!((m.focal_length_mm.expect("FocalLength 37386") - 4.2).abs() < 1e-12);
        assert_eq!(m.focal_length_35mm, Some(26.0));
        assert_eq!(m.focal_plane_resolution_unit, Some(2));
        assert_eq!((m.main_width, m.main_height), (4000, 3000));
        let (fx, fy) = m
            .exif_intrinsics_px(m.main_width)
            .expect("EXIF focal-plane intrinsics");
        let fx_expect = 4.2 * 4000.0 / 25.4;
        let fy_expect = 4.2 * 3000.0 / 25.4;
        assert!((fx - fx_expect).abs() < 1e-9, "fx {fx} != {fx_expect}");
        assert!((fy - fy_expect).abs() < 1e-9, "fy {fy} != {fy_expect}");
        println!("EXIF intrinsics: fx={fx:.3} px fy={fy:.3} px (f=4.2 mm, 4000/3000 px per inch)");

        // 35 mm fallback when the focal-plane tags are absent: square pixels on a 36 mm frame.
        let buf = build_exif_dng(4000, 3000, Some(4.2), Some(26), None, None, None, None);
        let m = parse_dng_bytes(&buf).expect("parse EXIF 35mm-only DNG");
        assert!(m.focal_plane_x_resolution.is_none());
        let (fx, fy) = m
            .exif_intrinsics_px(4000)
            .expect("35 mm-equivalent fallback intrinsics");
        assert!((fx - 26.0 * 4000.0 / 36.0).abs() < 1e-9, "fx {fx}");
        assert_eq!(fx, fy, "35 mm fallback assumes square pixels");
        println!("EXIF 35mm fallback: fx={fx:.3} px (f35=26 mm, 4000 px wide)");
    }

    // ------------------------------------------------------------------
    // JPEG / PNG still ingest: container headers + EXIF APP1 / eXIf blobs
    // ------------------------------------------------------------------

    /// Wrap a TIFF/EXIF blob in a minimal JPEG: SOI, APP1 `Exif\0\0`, SOF0, EOI.
    fn jpeg_with_exif(tiff: &[u8], width: u16, height: u16) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI
        let app1_len = 2 + 6 + tiff.len();
        assert!(app1_len <= u16::MAX as usize, "APP1 payload too large");
        out.extend_from_slice(&[0xFF, 0xE1]); // APP1
        out.extend_from_slice(&(app1_len as u16).to_be_bytes());
        out.extend_from_slice(b"Exif\0\0");
        out.extend_from_slice(tiff);
        // SOF0: precision 8, height, width, one component.
        out.extend_from_slice(&[0xFF, 0xC0]);
        out.extend_from_slice(&11u16.to_be_bytes()); // 2 + 1 + 2 + 2 + 1 + 3
        out.push(8);
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.push(1);
        out.extend_from_slice(&[1, 0x11, 0]);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn adler32(data: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &x in data {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        (b << 16) | a
    }

    fn png_chunk(out: &mut Vec<u8>, typ: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(typ);
        out.extend_from_slice(data);
        let mut crc_input = Vec::with_capacity(4 + data.len());
        crc_input.extend_from_slice(typ);
        crc_input.extend_from_slice(data);
        out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
    }

    fn png_ihdr(width: u32, height: u32, color_type: u8) -> Vec<u8> {
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
        ihdr
    }

    /// Minimal PNG carrying only IHDR + eXIf + IEND (metadata tests need no pixels).
    fn png_with_exif(tiff: &[u8], width: u32, height: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        png_chunk(&mut out, b"IHDR", &png_ihdr(width, height, 2));
        png_chunk(&mut out, b"eXIf", tiff);
        png_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// ImageMagick raw-profile `tEXt` value: `\n<name>\n<length:8>\n<hex, 72 chars/line>`.
    fn raw_profile_text(name: &str, profile: &[u8]) -> String {
        let mut s = format!("\n{name}\n{:8}\n", profile.len());
        for (i, byte) in profile.iter().enumerate() {
            s.push_str(&format!("{byte:02x}"));
            if i % 36 == 35 {
                s.push('\n');
            }
        }
        s
    }

    /// Minimal PNG carrying only IHDR + one tEXt chunk + IEND.
    fn png_with_text(keyword: &str, text: &str, width: u32, height: u32) -> Vec<u8> {
        let mut data = Vec::new();
        data.extend_from_slice(keyword.as_bytes());
        data.push(0);
        data.extend_from_slice(text.as_bytes());
        let mut out = Vec::new();
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        png_chunk(&mut out, b"IHDR", &png_ihdr(width, height, 2));
        png_chunk(&mut out, b"tEXt", &data);
        png_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// zlib stream with one stored (uncompressed) deflate block: a valid PNG IDAT.
    fn zlib_stored(raw: &[u8]) -> Vec<u8> {
        assert!(raw.len() <= u16::MAX as usize);
        let mut out = vec![0x78, 0x01];
        out.push(0x01); // BFINAL = 1, BTYPE = 00 (stored)
        let len = raw.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(raw);
        out.extend_from_slice(&adler32(raw).to_be_bytes());
        out
    }

    /// Real 8-bit RGB PNG with the given filtered scanlines (filter byte 0 per row),
    /// optionally carrying an `eXIf` TIFF blob before the pixel data.
    fn png_rgb_stored_with_exif(
        width: u32,
        height: u32,
        scanlines: &[u8],
        exif: Option<&[u8]>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        png_chunk(&mut out, b"IHDR", &png_ihdr(width, height, 2));
        if let Some(tiff) = exif {
            png_chunk(&mut out, b"eXIf", tiff);
        }
        png_chunk(&mut out, b"IDAT", &zlib_stored(scanlines));
        png_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Real 8-bit RGB PNG with the given filtered scanlines (filter byte 0 per row).
    fn png_rgb_stored(width: u32, height: u32, scanlines: &[u8]) -> Vec<u8> {
        png_rgb_stored_with_exif(width, height, scanlines, None)
    }

    #[test]
    fn jpeg_app1_exif_reproduces_the_dng_intrinsics() {
        let tiff = build_exif_dng(
            4000,
            3000,
            Some(4.2),
            Some(26),
            Some(4000.0),
            Some(3000.0),
            Some(2),
            None,
        );
        let jpeg = jpeg_with_exif(&tiff, 4000, 3000);
        assert_eq!(
            still_image_dimensions(&jpeg).expect("JPEG SOF0 dimensions"),
            (4000, 3000)
        );
        let exif = still_exif_intrinsics(&jpeg)
            .expect("parse JPEG APP1")
            .expect("APP1 Exif\\0\\0 blob");
        assert_eq!(exif.focal_length_mm, Some(4.2));
        assert_eq!(exif.focal_plane_resolution_unit, Some(2));
        assert_eq!(
            (exif.pixel_x_dimension, exif.pixel_y_dimension),
            (Some(4000), Some(3000))
        );
        assert_eq!(exif.sensing_method, Some(2));
        let (fx, fy, source) = exif
            .intrinsics_px(exif.pixel_x_dimension.unwrap_or(4000))
            .expect("EXIF focal-plane intrinsics");
        assert!((fx - 661.4173228346457).abs() < 1e-9, "fx {fx}");
        assert!((fy - 496.06299212598424).abs() < 1e-9, "fy {fy}");
        assert_eq!(source, EXIF_SOURCE_FOCAL_PLANE);
        assert_eq!(
            format!("JPEG APP1 EXIF intrinsics: fx={fx:.3} px fy={fy:.3} px (source: {source})"),
            "JPEG APP1 EXIF intrinsics: fx=661.417 px fy=496.063 px \
             (source: EXIF SubIFD 34665 focal metadata)"
        );

        // 35 mm-equivalent fallback when the focal-plane tags are absent.
        let tiff = build_exif_dng(4000, 3000, Some(4.2), Some(26), None, None, None, None);
        let jpeg = jpeg_with_exif(&tiff, 4000, 3000);
        let exif = still_exif_intrinsics(&jpeg).unwrap().unwrap();
        let (fx, fy, source) = exif.intrinsics_px(4000).expect("35 mm fallback");
        assert!((fx - 2888.888888888889).abs() < 1e-9, "fx {fx}");
        assert_eq!(fx, fy);
        assert_eq!(source, EXIF_SOURCE_35MM);
        println!(
            "JPEG APP1 EXIF intrinsics: fx={fx:.3} px fy={fy:.3} px (source: {source}, \
             f35=26 mm on 4000 px)"
        );
    }

    #[test]
    fn png_exif_chunk_reproduces_the_dng_intrinsics() {
        let tiff = build_exif_dng(
            4000,
            3000,
            Some(4.2),
            Some(26),
            Some(4000.0),
            Some(3000.0),
            Some(2),
            None,
        );
        let png = png_with_exif(&tiff, 4000, 3000);
        assert_eq!(
            still_image_dimensions(&png).expect("PNG IHDR dimensions"),
            (4000, 3000)
        );
        let exif = still_exif_intrinsics(&png)
            .expect("parse PNG eXIf")
            .expect("eXIf chunk");
        let (fx, fy, source) = exif.intrinsics_px(4000).expect("EXIF intrinsics");
        assert!((fx - 661.4173228346457).abs() < 1e-9, "fx {fx}");
        assert!((fy - 496.06299212598424).abs() < 1e-9, "fy {fy}");
        assert_eq!(source, EXIF_SOURCE_FOCAL_PLANE);
        println!("PNG eXIf intrinsics: fx={fx:.3} px fy={fy:.3} px (source: {source})");

        // A container with no EXIF blob is valid and reports no intrinsics.
        let bare = png_rgb_stored(1, 1, &[0, 0, 0, 0]);
        assert!(still_exif_intrinsics(&bare).expect("bare PNG").is_none());
        assert!(still_image_dimensions(b"not an image").is_err());
    }

    /// The real capture set carries no `eXIf` chunk: its EXIF arrives as the ImageMagick
    /// `Raw profile type exif` tEXt payload (hex, `Exif\0\0` APP1 prefix, and no
    /// FocalPlaneXResolution tags). Decoding it must reproduce the DNG intrinsics through the
    /// focal-plane route when those tags exist, and through the 35 mm fallback on the real
    /// tag set (`FocalLengthIn35mmFilm = 23`).
    ///
    /// Sabotage: removing the `b"tEXt"` arm (the old container walk) makes every EXIF
    /// assertion below fail with `Ok(None)`.
    #[test]
    fn png_raw_profile_text_exif_reproduces_the_dng_intrinsics() {
        let tiff = build_exif_dng(
            4000,
            3000,
            Some(4.2),
            Some(26),
            Some(4000.0),
            Some(3000.0),
            Some(2),
            None,
        );
        let mut profile = b"Exif\0\0".to_vec();
        profile.extend_from_slice(&tiff);
        let png = png_with_text(
            "Raw profile type exif",
            &raw_profile_text("exif", &profile),
            4000,
            3000,
        );
        assert_eq!(
            still_image_dimensions(&png).expect("PNG IHDR with a tEXt chunk"),
            (4000, 3000)
        );
        let exif = still_exif_intrinsics(&png)
            .expect("parse raw profile")
            .expect("tEXt EXIF profile");
        assert_eq!(exif.focal_length_mm, Some(4.2));
        assert_eq!(exif.focal_plane_resolution_unit, Some(2));
        let (fx, fy, source) = exif
            .intrinsics_px(4000)
            .expect("EXIF focal-plane intrinsics");
        assert!((fx - 661.4173228346457).abs() < 1e-9, "fx {fx}");
        assert!((fy - 496.06299212598424).abs() < 1e-9, "fy {fy}");
        assert_eq!(source, EXIF_SOURCE_FOCAL_PLANE);

        // The real capture's tag set: FocalLength 5.4 mm + FocalLengthIn35mmFilm 23, no
        // focal-plane resolution, and no Exif\0\0 prefix (bare TIFF profile).
        let tiff = build_exif_dng(8160, 6120, Some(5.4), Some(23), None, None, None, None);
        let png = png_with_text(
            "Raw profile type exif",
            &raw_profile_text("exif", &tiff),
            8160,
            6120,
        );
        let exif = still_exif_intrinsics(&png).unwrap().unwrap();
        assert_eq!(exif.focal_length_35mm, Some(23.0));
        let (fx, fy, source) = exif
            .intrinsics_px_canonical(8160, 6120)
            .expect("35 mm-equivalent fallback");
        let expect = 23.0 * 8160.0 / 36.0;
        assert!((fx - expect).abs() < 1e-9, "fx {fx} != {expect}");
        assert_eq!(fx, fy);
        assert_eq!(source, EXIF_SOURCE_35MM);
        println!("PNG raw-profile EXIF intrinsics: fx={fx:.2} px fy={fy:.2} px (source: {source})");

        // A non-EXIF tEXt payload and a malformed profile both report no intrinsics rather
        // than failing the container parse.
        let png = png_with_text("Comment", "not a profile", 4, 4);
        assert!(still_exif_intrinsics(&png).expect("comment PNG").is_none());
        let png = png_with_text("Raw profile type exif", "\nexif\n       8\nzz", 4, 4);
        assert!(
            still_exif_intrinsics(&png)
                .expect("malformed profile")
                .is_none()
        );
    }

    #[test]
    fn ffmpeg_decodes_a_png_to_linear_rgb_with_an_exact_byte_count() {
        // 2x2 RGB: red, green / blue, mid-grey.
        let pixels: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [128, 128, 128]];
        let mut scanlines = Vec::new();
        for row in 0..2 {
            scanlines.push(0u8); // filter: none
            for col in 0..2 {
                scanlines.extend_from_slice(&pixels[row * 2 + col]);
            }
        }
        let png = png_rgb_stored(2, 2, &scanlines);
        let path = std::env::temp_dir().join(format!(
            "abras_still_decode_{}_{}.png",
            std::process::id(),
            line!()
        ));
        std::fs::write(&path, &png).expect("write PNG fixture");
        let decoded = decode_still_file(&path).expect("ffmpeg PNG decode");
        let _ = std::fs::remove_file(&path);

        assert_eq!((decoded.width, decoded.height), (2, 2));
        assert_eq!(decoded.rgb.len(), 4);
        assert!((decoded.rgb[0][0] - 1.0).abs() < 1e-12);
        assert!((decoded.rgb[0][2]).abs() < 1e-12);
        assert!((decoded.rgb[1][1] - 1.0).abs() < 1e-12);
        assert!((decoded.rgb[2][2] - 1.0).abs() < 1e-12);
        let grey_linear = srgb_to_linear(128.0 / 255.0);
        assert!(
            (decoded.rgb[3][0] - grey_linear).abs() < 1e-9,
            "grey {} vs linear {}",
            decoded.rgb[3][0],
            grey_linear
        );
        assert!((decoded.luma[3] - grey_linear).abs() < 1e-9);
        println!(
            "ffmpeg PNG decode: 2x2 RGB24, sRGB 128 -> linear {:.6}, exact 12-byte read",
            decoded.rgb[3][0]
        );
    }

    #[test]
    fn exif_orientation_maps_every_tag_onto_the_canonical_grid() {
        // 3x2 stored grid: each pixel's R/G carries its stored (x, y) so the mapping is
        // checkable exactly, and luma carries the stored linear index.
        let (w, h) = (3usize, 2usize);
        let mut rgb = Vec::new();
        let mut luma = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgb.push([x as f64, y as f64, 0.0]);
                luma.push((y * w + x) as f64);
            }
        }
        // (tag, canonical width, canonical height, expected source pixels row-major).
        type OrientationCase = (u16, usize, usize, &'static [(usize, usize)]);
        let cases: [OrientationCase; 8] = [
            (1, 3, 2, &[(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]),
            (2, 3, 2, &[(2, 0), (1, 0), (0, 0), (2, 1), (1, 1), (0, 1)]),
            (3, 3, 2, &[(2, 1), (1, 1), (0, 1), (2, 0), (1, 0), (0, 0)]),
            (4, 3, 2, &[(0, 1), (1, 1), (2, 1), (0, 0), (1, 0), (2, 0)]),
            (5, 2, 3, &[(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]),
            (6, 2, 3, &[(0, 1), (0, 0), (1, 1), (1, 0), (2, 1), (2, 0)]),
            (7, 2, 3, &[(2, 1), (2, 0), (1, 1), (1, 0), (0, 1), (0, 0)]),
            (8, 2, 3, &[(2, 0), (2, 1), (1, 0), (1, 1), (0, 0), (0, 1)]),
        ];
        for (tag, out_w, out_h, expected) in cases {
            let orientation = ExifOrientation::from_tag(tag).expect("valid orientation tag");
            assert_eq!(orientation.tag(), tag);
            let (got_w, got_h, got_rgb, got_luma) =
                apply_exif_orientation(orientation, w, h, rgb.clone(), luma.clone());
            assert_eq!((got_w, got_h), (out_w, out_h), "tag {tag} dimensions");
            for (i, &(sx, sy)) in expected.iter().enumerate() {
                assert_eq!(got_rgb[i][0] as usize, sx, "tag {tag} pixel {i} source x");
                assert_eq!(got_rgb[i][1] as usize, sy, "tag {tag} pixel {i} source y");
                assert_eq!(
                    got_luma[i] as usize,
                    sy * w + sx,
                    "tag {tag} luma {i} source index"
                );
            }
        }
        println!("EXIF orientation: all 8 tags map a 3x2 grid exactly (dims swap for 5-8)");
    }

    #[test]
    fn exif_orientation_swaps_intrinsics_for_quarter_turns() {
        let exif = ExifStillIntrinsics {
            focal_length_mm: Some(4.2),
            focal_plane_x_resolution: Some(4000.0),
            focal_plane_y_resolution: Some(3000.0),
            focal_plane_resolution_unit: Some(2),
            pixel_x_dimension: Some(4000),
            pixel_y_dimension: Some(3000),
            orientation: Some(1),
            ..ExifStillIntrinsics::default()
        };
        let (fx, fy, _) = exif.intrinsics_px_canonical(4000, 3000).expect("identity");
        assert!((fx - 661.4173228346457).abs() < 1e-9, "fx {fx}");
        assert!((fy - 496.06299212598424).abs() < 1e-9, "fy {fy}");

        let exif6 = ExifStillIntrinsics {
            orientation: Some(6),
            ..exif
        };
        let (fx6, fy6, _) = exif6
            .intrinsics_px_canonical(3000, 4000)
            .expect("rotate 90");
        assert!((fx6 - 496.06299212598424).abs() < 1e-9, "fx6 {fx6}");
        assert!((fy6 - 661.4173228346457).abs() < 1e-9, "fy6 {fy6}");
        assert_ne!(fx6, fy6, "a quarter turn must swap fx and fy");

        for tag in [5u16, 7, 8] {
            let e = ExifStillIntrinsics {
                orientation: Some(tag),
                ..exif
            };
            let (sx, sy, _) = e.intrinsics_px_canonical(3000, 4000).unwrap();
            assert!(
                (sx - 496.06299212598424).abs() < 1e-9 && (sy - 661.4173228346457).abs() < 1e-9,
                "tag {tag} must swap fx/fy"
            );
        }
        for tag in [3u16, 4] {
            let e = ExifStillIntrinsics {
                orientation: Some(tag),
                ..exif
            };
            let (nx, ny, _) = e.intrinsics_px_canonical(4000, 3000).unwrap();
            assert!(
                (nx - 661.4173228346457).abs() < 1e-9 && (ny - 496.06299212598424).abs() < 1e-9,
                "tag {tag} must not swap fx/fy"
            );
        }

        // 35 mm fallback: the stored sensor width feeds the 36 mm frame before the swap.
        let exif35 = ExifStillIntrinsics {
            focal_length_35mm: Some(26.0),
            orientation: Some(8),
            ..ExifStillIntrinsics::default()
        };
        let (fx8, fy8, src) = exif35
            .intrinsics_px_canonical(3000, 4000)
            .expect("35 mm fallback");
        assert_eq!(src, EXIF_SOURCE_35MM);
        assert!((fx8 - 2888.888888888889).abs() < 1e-9, "fx8 {fx8}");
        assert_eq!(fx8, fy8);
        println!(
            "EXIF orientation intrinsics: tag 6 fx={fx6:.3} fy={fy6:.3} (stored width 4000, swapped)"
        );
    }

    #[test]
    fn exif_orientation_rotates_decoded_png_pixels_end_to_end() {
        // 3x2 stored PNG; each pixel's red channel encodes its stored index (1..=6) so the
        // canonical order is checkable through ffmpeg + the EXIF orientation pass.
        let (w, h) = (3usize, 2usize);
        let mut scanlines = Vec::new();
        for y in 0..h {
            scanlines.push(0u8);
            for x in 0..w {
                let idx = y * w + x + 1;
                scanlines.extend_from_slice(&[(idx * 40) as u8, 0, 0]);
            }
        }
        let tiff = build_exif_dng(w as u32, h as u32, None, None, None, None, None, Some(6));
        let png = png_rgb_stored_with_exif(w as u32, h as u32, &scanlines, Some(&tiff));
        let path = std::env::temp_dir().join(format!(
            "abras_orient_{}_{}.png",
            std::process::id(),
            line!()
        ));
        std::fs::write(&path, &png).expect("write orientation fixture");
        let decoded = decode_still_file(&path).expect("decode oriented PNG");
        let _ = std::fs::remove_file(&path);

        assert_eq!(decoded.orientation, Some(ExifOrientation::Rotate90));
        assert_eq!(
            (decoded.width, decoded.height),
            (2, 3),
            "tag 6 must swap the axes"
        );
        // 90 CW of [1 2 3 / 4 5 6] is [4 1 / 5 2 / 6 3].
        let expected = [4usize, 1, 5, 2, 6, 3];
        for (i, &idx) in expected.iter().enumerate() {
            let want = srgb_to_linear((idx * 40) as f64 / 255.0);
            assert!(
                (decoded.rgb[i][0] - want).abs() < 1e-9,
                "pixel {i}: {} vs {want} (expected stored index {idx})",
                decoded.rgb[i][0]
            );
        }
        println!("EXIF orientation e2e: PNG 3x2 tag 6 -> 2x3, pixel order {expected:?}");
    }

    /// Minimal valid LinearRaw DNG (photometric 34892, 8 bits, 3 samples/pixel, one strip)
    /// with EXIF `Orientation` in IFD0. LinearRaw keeps the stored samples unchanged
    /// (`value / 255`), so the orientation mapping is directly checkable after development.
    fn build_linear_dng_with_orientation(
        width: u32,
        height: u32,
        rgb8: &[u8],
        orientation: u16,
    ) -> Vec<u8> {
        assert_eq!(rgb8.len(), (width * height * 3) as usize);
        const ENTRIES: u32 = 12;
        let ifd0_off = 8u32;
        let pix_off = ifd0_off + 2 + ENTRIES * 12 + 4;
        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&ifd0_off.to_le_bytes());
        out.extend_from_slice(&(ENTRIES as u16).to_le_bytes());
        let mut push = |tag: u16, typ: u16, count: u32, val: [u8; 4]| {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&typ.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
            out.extend_from_slice(&val);
        };
        let short = |v: u16| {
            let mut b = [0u8; 4];
            b[..2].copy_from_slice(&v.to_le_bytes());
            b
        };
        push(TAG_IMAGE_WIDTH, 4, 1, width.to_le_bytes());
        push(TAG_IMAGE_LENGTH, 4, 1, height.to_le_bytes());
        push(TAG_BITS_PER_SAMPLE, 3, 1, short(8));
        push(TAG_COMPRESSION, 3, 1, short(1));
        push(TAG_PHOTOMETRIC, 3, 1, short(34892));
        push(TAG_STRIP_OFFSETS, 4, 1, pix_off.to_le_bytes());
        push(TAG_ORIENTATION, 3, 1, short(orientation));
        push(TAG_SAMPLES_PER_PIXEL, 3, 1, short(3));
        push(TAG_ROWS_PER_STRIP, 4, 1, height.to_le_bytes());
        push(
            TAG_STRIP_BYTE_COUNTS,
            4,
            1,
            (rgb8.len() as u32).to_le_bytes(),
        );
        push(284, 3, 1, short(1)); // PlanarConfiguration = chunky
        push(TAG_DNG_VERSION, 1, 4, [1, 7, 0, 0]);
        out.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(out.len(), pix_off as usize);
        out.extend_from_slice(rgb8);
        out
    }

    #[test]
    fn exif_orientation_rotates_decoded_dng_pixels_after_development() {
        let (w, h) = (3usize, 2usize);
        let mut rgb8 = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x + 1;
                rgb8.extend_from_slice(&[(idx * 40) as u8, 0, 0]);
            }
        }

        // Identity first: proves the fixture decodes in stored order, so the tag-6 assertion
        // below isolates the rotation rather than a fixture mistake.
        let identity = decode_dng_bytes(&build_linear_dng_with_orientation(3, 2, &rgb8, 1))
            .expect("decode identity LinearRaw DNG");
        assert_eq!((identity.width, identity.height), (3, 2));
        for (i, px) in identity.rgb.iter().enumerate() {
            let want = ((i + 1) * 40) as f64 / 255.0;
            assert!(
                (px[0] - want).abs() < 1e-9,
                "identity pixel {i}: {} vs {want}",
                px[0]
            );
        }

        // Tag 6 (90 CW) of [1 2 3 / 4 5 6] is [4 1 / 5 2 / 6 3].
        let rotated = decode_dng_bytes(&build_linear_dng_with_orientation(3, 2, &rgb8, 6))
            .expect("decode rotated LinearRaw DNG");
        assert_eq!((rotated.width, rotated.height), (2, 3));
        assert_eq!(
            rotated.orientation,
            Some(ExifOrientation::Rotate90),
            "the decoded image must expose the applied tag for the intrinsics swap"
        );
        assert_eq!(
            (rotated.meta.main_width, rotated.meta.main_height),
            (3, 2),
            "metadata stays in stored (sensor) coordinates"
        );
        let expected = [4usize, 1, 5, 2, 6, 3];
        for (i, &idx) in expected.iter().enumerate() {
            let want = (idx * 40) as f64 / 255.0;
            assert!(
                (rotated.rgb[i][0] - want).abs() < 1e-9,
                "rotated pixel {i}: {} vs {want} (expected stored index {idx})",
                rotated.rgb[i][0]
            );
            assert!(
                (rotated.luma[i] - 0.2126 * want).abs() < 1e-9,
                "rotated luma {i} must follow the same mapping"
            );
        }
        println!(
            "EXIF orientation DNG: LinearRaw 3x2 tag 6 -> 2x3, pixel order {expected:?}, \
             meta stays 3x2"
        );
    }
}

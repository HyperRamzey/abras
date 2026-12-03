//! PLY mesh I/O (ASCII and binary little-endian) plus OBJ entry points.
//!
//! PLY coordinates are read and written verbatim: this module never rescales
//! or recenters them, so millimetre-authored scans stay in millimetres and
//! metre-authored scans stay in metres. The OBJ wrappers deliberately delegate
//! to [`TriangleMesh::from_obj_str`] and [`TriangleMesh::from_obj_file`], which
//! are the loaders the rest of the pipeline already uses; those rescale
//! millimetre-scale meshes to metres and recenter them (see their docs).
//!
//! Supported PLY subset: `ascii` and `binary_little_endian` version 1.0,
//! a single `vertex` element with `x`/`y`/`z` and optional `nx`/`ny`/`nz`, and
//! an optional `face` element with a `vertex_indices` (or `vertex_index`) list.
//! Faces with more than three vertices are fan-triangulated deterministically
//! as `(v0, vi, vi+1)`. Unknown elements and properties are parsed and skipped.

use crate::bem::TriangleMesh;
use crate::error::{Error, Result};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Largest element count accepted from a PLY header.
pub const MAX_ELEMENT_COUNT: usize = 100_000_000;
/// Largest number of vertices accepted in a single face before triangulation.
pub const MAX_FACE_VERTICES: usize = 1_000_000;

/// On-disk PLY encoding selected by the writer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlyFormat {
    /// Whitespace-separated decimal text.
    Ascii,
    /// Little-endian binary records after the header.
    BinaryLittleEndian,
}

impl PlyFormat {
    fn tag(self) -> &'static str {
        match self {
            Self::Ascii => "ascii",
            Self::BinaryLittleEndian => "binary_little_endian",
        }
    }
}

/// Triangle mesh with optional per-vertex normals, in the units stored in the file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlyMesh {
    /// Vertex positions, in file units and file order.
    pub vertices: Vec<[f64; 3]>,
    /// Per-vertex normals, parallel to `vertices`, when the file carries them.
    pub normals: Option<Vec<[f64; 3]>>,
    /// Triangle faces as zero-based vertex indices.
    pub faces: Vec<[usize; 3]>,
}

impl PlyMesh {
    /// Build a PLY mesh from an existing triangle mesh without changing coordinates.
    pub fn from_triangle_mesh(mesh: &TriangleMesh) -> Self {
        Self {
            vertices: mesh.vertices.clone(),
            normals: None,
            faces: mesh.faces.clone(),
        }
    }

    /// Convert to the pipeline's [`TriangleMesh`], preserving coordinates verbatim.
    ///
    /// Unlike the OBJ loaders, this performs no scale detection and no recentering.
    pub fn to_triangle_mesh(&self) -> Result<TriangleMesh> {
        self.validate()?;
        Ok(TriangleMesh {
            vertices: self.vertices.clone(),
            faces: self.faces.clone(),
        })
    }

    fn validate(&self) -> Result<()> {
        if let Some(normals) = &self.normals {
            if normals.len() != self.vertices.len() {
                return Err(Error::msg(format!(
                    "PLY mesh has {} normals for {} vertices",
                    normals.len(),
                    self.vertices.len()
                )));
            }
            for (i, n) in normals.iter().enumerate() {
                if !n.iter().all(|v| v.is_finite()) {
                    return Err(Error::msg(format!("PLY normal {i} is not finite: {n:?}")));
                }
            }
        }
        for (i, v) in self.vertices.iter().enumerate() {
            if !v.iter().all(|c| c.is_finite()) {
                return Err(Error::msg(format!("PLY vertex {i} is not finite: {v:?}")));
            }
        }
        for (i, f) in self.faces.iter().enumerate() {
            for &idx in f {
                if idx >= self.vertices.len() {
                    return Err(Error::msg(format!(
                        "PLY face {i} references vertex {idx}, but the mesh has {} vertices",
                        self.vertices.len()
                    )));
                }
            }
            if f[0] == f[1] || f[1] == f[2] || f[2] == f[0] {
                return Err(Error::msg(format!("PLY face {i} is degenerate: {f:?}")));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Header model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl ScalarType {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn is_integer(self) -> bool {
        !matches!(self, Self::F32 | Self::F64)
    }

    fn range(self) -> Option<(i64, i64)> {
        Some(match self {
            Self::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
            Self::U8 => (0, i64::from(u8::MAX)),
            Self::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
            Self::U16 => (0, i64::from(u16::MAX)),
            Self::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
            Self::U32 => (0, i64::from(u32::MAX)),
            Self::F32 | Self::F64 => return None,
        })
    }
}

impl std::fmt::Display for ScalarType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::I8 => "char",
            Self::U8 => "uchar",
            Self::I16 => "short",
            Self::U16 => "ushort",
            Self::I32 => "int",
            Self::U32 => "uint",
            Self::F32 => "float",
            Self::F64 => "double",
        })
    }
}

#[derive(Clone, Debug)]
enum PropKind {
    Scalar(ScalarType),
    List { count: ScalarType, item: ScalarType },
}

#[derive(Clone, Debug)]
struct Property {
    name: String,
    kind: PropKind,
}

#[derive(Clone, Debug)]
struct Element {
    name: String,
    count: usize,
    props: Vec<Property>,
}

impl Element {
    fn scalar(&self, name: &str) -> Option<ScalarType> {
        self.props.iter().find_map(|p| {
            if p.name == name
                && let PropKind::Scalar(t) = p.kind
            {
                return Some(t);
            }
            None
        })
    }

    fn index_list(&self) -> Option<(&str, ScalarType, ScalarType)> {
        self.props.iter().find_map(|p| {
            if p.name != "vertex_indices" && p.name != "vertex_index" {
                return None;
            }
            match p.kind {
                PropKind::List { count, item } => Some((p.name.as_str(), count, item)),
                PropKind::Scalar(_) => None,
            }
        })
    }
}

struct Header {
    format: PlyFormat,
    elements: Vec<Element>,
}

fn split_header(bytes: &[u8]) -> Result<(Vec<&str>, usize)> {
    let mut lines = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let newline = bytes[pos..].iter().position(|&b| b == b'\n');
        let (raw, next) = match newline {
            Some(rel) => (&bytes[pos..pos + rel], pos + rel + 1),
            None => (&bytes[pos..], bytes.len()),
        };
        let line =
            std::str::from_utf8(raw).map_err(|_| Error::msg("PLY header is not valid UTF-8"))?;
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line == "end_header" {
            return Ok((lines, next));
        }
        lines.push(line);
        pos = next;
        if lines.len() > 10_000 {
            return Err(Error::msg("PLY header is unreasonably large"));
        }
    }
    Err(Error::msg("PLY header has no end_header line"))
}

/// Pure predicate for this module's sabotage switches: only the exact strings `1` and
/// `true` enable a leg. `0`, empty, padded or any other value is disabled, so a gate or
/// profiling matrix that exports every sabotage flag as `0` cannot perturb header parsing.
#[cfg(test)]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_MESH_IO_MAGIC_TRAILING=1|true` restores the old fallthrough (a magic
/// line with extra fields is not refused here), so
/// `header_directives_reject_trailing_tokens` is shown red under perturbation.
///
/// Read once per process: [`parse_header`] checks this for every header line, and a
/// per-line environment read on that path would be a presence-sensitive live-path getenv.
#[cfg(test)]
fn magic_trailing_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_MESH_IO_MAGIC_TRAILING")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn magic_trailing_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_MESH_IO_ASCII_SPLIT=1|true` restores the pre-fix ASCII writer that put a
/// vertex's normals on their own line, so
/// `ascii_writer_puts_a_whole_vertex_on_one_line` is shown red under perturbation.
///
/// Read once per process, matching [`magic_trailing_sabotage`].
#[cfg(test)]
fn ascii_vertex_split_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_MESH_IO_ASCII_SPLIT")
                .ok()
                .as_deref(),
        )
    })
}

#[cfg(not(test))]
#[inline]
fn ascii_vertex_split_sabotage() -> bool {
    false
}

fn parse_header(bytes: &[u8]) -> Result<(Header, usize)> {
    let (lines, data_offset) = split_header(bytes)?;
    let mut format = None;
    let mut elements: Vec<Element> = Vec::new();
    let mut current: Option<usize> = None;

    for (line_no, line) in lines.iter().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut words = line.split_whitespace();
        let directive = words.next().unwrap_or("");
        match directive {
            "ply" => {
                if line_no != 0 {
                    return Err(Error::msg("PLY magic must be the first header line"));
                }
                // Without this the trailing-token case falls through to the post-loop
                // "missing leading `ply` line" check and misreports a present-but-malformed
                // magic line as an absent one. Every other structured directive already
                // refuses extra fields; the magic line must name its own error.
                //
                // `ABRAS_SABOTAGE_MESH_IO_MAGIC_TRAILING=1|true` restores the old fallthrough
                // so `header_directives_reject_trailing_tokens` is shown red under perturbation.
                if !magic_trailing_sabotage() && words.next().is_some() {
                    return Err(Error::msg(format!(
                        "PLY magic line has extra fields: `{line}`"
                    )));
                }
            }
            "format" => {
                if format.is_some() {
                    return Err(Error::msg("PLY header has more than one format line"));
                }
                if current.is_some() || !elements.is_empty() {
                    return Err(Error::msg("PLY format line must precede element lines"));
                }
                let encoding = words
                    .next()
                    .ok_or_else(|| Error::msg("PLY format line is missing its encoding"))?;
                let version = words
                    .next()
                    .ok_or_else(|| Error::msg("PLY format line is missing its version"))?;
                if words.next().is_some() {
                    return Err(Error::msg(format!(
                        "PLY format line has extra fields: `{line}`"
                    )));
                }
                if version != "1.0" {
                    return Err(Error::msg(format!(
                        "unsupported PLY version {version:?}; only 1.0 is defined"
                    )));
                }
                format = Some(match encoding {
                    "ascii" => PlyFormat::Ascii,
                    "binary_little_endian" => PlyFormat::BinaryLittleEndian,
                    "binary_big_endian" => {
                        return Err(Error::msg(
                            "PLY binary_big_endian is not supported; use ascii or binary_little_endian",
                        ));
                    }
                    other => return Err(Error::msg(format!("unknown PLY data format {other:?}"))),
                });
            }
            "comment" | "obj_info" => {}
            "element" => {
                if format.is_none() {
                    return Err(Error::msg(
                        "PLY element line appears before the format line",
                    ));
                }
                let name = words
                    .next()
                    .ok_or_else(|| Error::msg("PLY element line is missing its name"))?;
                let count = words.next().ok_or_else(|| {
                    Error::msg(format!("PLY element {name:?} is missing its count"))
                })?;
                if words.next().is_some() {
                    return Err(Error::msg(format!(
                        "PLY element line has extra fields: `{line}`"
                    )));
                }
                let count: u64 = count.parse().map_err(|_| {
                    Error::msg(format!("PLY element {name:?} has invalid count {count:?}"))
                })?;
                let count = usize::try_from(count).map_err(|_| {
                    Error::msg(format!(
                        "PLY element {name:?} count {count} does not fit in memory"
                    ))
                })?;
                if count > MAX_ELEMENT_COUNT {
                    return Err(Error::msg(format!(
                        "PLY element {name:?} count {count} exceeds the {MAX_ELEMENT_COUNT} limit"
                    )));
                }
                if (name == "vertex" || name == "face") && elements.iter().any(|e| e.name == name) {
                    return Err(Error::msg(format!(
                        "PLY header has more than one {name:?} element"
                    )));
                }
                elements.push(Element {
                    name: name.to_string(),
                    count,
                    props: Vec::new(),
                });
                current = Some(elements.len() - 1);
            }
            "property" => {
                let idx = current.ok_or_else(|| {
                    Error::msg("PLY property line appears before any element line")
                })?;
                let first = words
                    .next()
                    .ok_or_else(|| Error::msg("PLY property line is missing its type"))?;
                let (kind, name) = if first == "list" {
                    let count_name = words
                        .next()
                        .ok_or_else(|| Error::msg("PLY list property is missing its count type"))?;
                    let item_name = words
                        .next()
                        .ok_or_else(|| Error::msg("PLY list property is missing its item type"))?;
                    let name = words
                        .next()
                        .ok_or_else(|| Error::msg("PLY list property is missing its name"))?;
                    let count = ScalarType::parse(count_name).ok_or_else(|| {
                        Error::msg(format!("unknown PLY property type {count_name:?}"))
                    })?;
                    let item = ScalarType::parse(item_name).ok_or_else(|| {
                        Error::msg(format!("unknown PLY property type {item_name:?}"))
                    })?;
                    if !count.is_integer() {
                        return Err(Error::msg(format!(
                            "PLY list count type {count} must be an integer"
                        )));
                    }
                    (PropKind::List { count, item }, name)
                } else {
                    let typ = ScalarType::parse(first).ok_or_else(|| {
                        Error::msg(format!("unknown PLY property type {first:?}"))
                    })?;
                    let name = words
                        .next()
                        .ok_or_else(|| Error::msg("PLY property line is missing its name"))?;
                    (PropKind::Scalar(typ), name)
                };
                if words.next().is_some() {
                    return Err(Error::msg(format!(
                        "PLY property line has extra fields: `{line}`"
                    )));
                }
                let element = &mut elements[idx];
                if element.props.iter().any(|p| p.name == name) {
                    return Err(Error::msg(format!(
                        "PLY element {:?} has duplicate property {name:?}",
                        element.name
                    )));
                }
                element.props.push(Property {
                    name: name.to_string(),
                    kind,
                });
            }
            other => {
                return Err(Error::msg(format!(
                    "unknown PLY header directive {other:?} on line {}",
                    line_no + 1
                )));
            }
        }
    }

    if lines.first().map(|l| l.trim()) != Some("ply") {
        return Err(Error::msg("not a PLY file: missing leading `ply` line"));
    }
    let format = format.ok_or_else(|| Error::msg("PLY header has no format line"))?;
    let header = Header { format, elements };
    validate_header(&header)?;
    Ok((header, data_offset))
}

fn validate_header(header: &Header) -> Result<()> {
    let vertex = header
        .elements
        .iter()
        .find(|e| e.name == "vertex")
        .ok_or_else(|| Error::msg("PLY header has no vertex element"))?;
    for axis in ["x", "y", "z"] {
        if vertex.scalar(axis).is_none() {
            return Err(Error::msg(format!(
                "PLY vertex element is missing the {axis:?} property"
            )));
        }
    }
    let normal_count = ["nx", "ny", "nz"]
        .iter()
        .filter(|axis| vertex.scalar(axis).is_some())
        .count();
    if normal_count != 0 && normal_count != 3 {
        return Err(Error::msg(
            "PLY vertex element must carry all of nx, ny and nz, or none of them",
        ));
    }
    if let Some(face) = header.elements.iter().find(|e| e.name == "face") {
        let mut lists = face
            .props
            .iter()
            .filter(|p| {
                (p.name == "vertex_indices" || p.name == "vertex_index")
                    && matches!(p.kind, PropKind::List { .. })
            })
            .map(|p| p.name.as_str());
        let Some(name) = lists.next() else {
            return Err(Error::msg(
                "PLY face element has no vertex_indices list property",
            ));
        };
        if lists.next().is_some() {
            return Err(Error::msg(
                "PLY face element has more than one vertex index list",
            ));
        }
        let (_, _, item) = face.index_list().expect("checked above");
        if !item.is_integer() {
            return Err(Error::msg(format!(
                "PLY face list {name:?} must use integer indices, not {item}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Data source
// ---------------------------------------------------------------------------

enum Source<'a> {
    Ascii(std::str::SplitAsciiWhitespace<'a>),
    Binary { bytes: &'a [u8], pos: usize },
}

impl<'a> Source<'a> {
    fn new(format: PlyFormat, data: &'a [u8]) -> Result<Self> {
        match format {
            PlyFormat::Ascii => {
                let text = std::str::from_utf8(data)
                    .map_err(|e| Error::msg(format!("PLY ASCII data is not valid UTF-8: {e}")))?;
                Ok(Self::Ascii(text.split_ascii_whitespace()))
            }
            PlyFormat::BinaryLittleEndian => Ok(Self::Binary {
                bytes: data,
                pos: 0,
            }),
        }
    }

    fn scalar(&mut self, typ: ScalarType) -> Result<f64> {
        match self {
            Self::Ascii(tokens) => {
                let token = tokens.next().ok_or_else(|| {
                    Error::msg(format!("PLY data ended early while reading a {typ}"))
                })?;
                scalar_from_str(token, typ)
            }
            Self::Binary { bytes, pos } => {
                let raw = take(bytes, pos, typ.size())?;
                Ok(scalar_from_le(raw, typ))
            }
        }
    }

    fn integer(&mut self, typ: ScalarType) -> Result<i64> {
        if !typ.is_integer() {
            return Err(Error::msg(format!(
                "PLY list counts and indices must be integers, not {typ}"
            )));
        }
        match self {
            Self::Ascii(tokens) => {
                let token = tokens.next().ok_or_else(|| {
                    Error::msg(format!("PLY data ended early while reading a {typ}"))
                })?;
                let value: i64 = token
                    .parse()
                    .map_err(|_| Error::msg(format!("PLY value {token:?} is not a valid {typ}")))?;
                check_int_range(value, typ)
            }
            Self::Binary { bytes, pos } => {
                let raw = take(bytes, pos, typ.size())?;
                Ok(int_from_le(raw, typ))
            }
        }
    }
}

fn take<'a>(bytes: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = pos
        .checked_add(len)
        .ok_or_else(|| Error::msg("PLY binary offset overflow"))?;
    if end > bytes.len() {
        return Err(Error::msg(format!(
            "PLY binary data truncated: need {len} byte(s) at offset {}, file has {}",
            *pos,
            bytes.len()
        )));
    }
    let out = &bytes[*pos..end];
    *pos = end;
    Ok(out)
}

fn scalar_from_str(token: &str, typ: ScalarType) -> Result<f64> {
    match typ {
        ScalarType::F32 => {
            let value: f32 = token
                .parse()
                .map_err(|_| Error::msg(format!("PLY value {token:?} is not a valid float")))?;
            Ok(f64::from(value))
        }
        ScalarType::F64 => {
            let value: f64 = token
                .parse()
                .map_err(|_| Error::msg(format!("PLY value {token:?} is not a valid double")))?;
            Ok(value)
        }
        _ => {
            let value: i64 = token
                .parse()
                .map_err(|_| Error::msg(format!("PLY value {token:?} is not a valid {typ}")))?;
            Ok(check_int_range(value, typ)? as f64)
        }
    }
}

fn check_int_range(value: i64, typ: ScalarType) -> Result<i64> {
    let (lo, hi) = typ
        .range()
        .ok_or_else(|| Error::msg(format!("{typ} is not an integer type")))?;
    if value < lo || value > hi {
        return Err(Error::msg(format!(
            "PLY value {value} is outside the range of {typ} ({lo}..={hi})"
        )));
    }
    Ok(value)
}

fn scalar_from_le(raw: &[u8], typ: ScalarType) -> f64 {
    match typ {
        ScalarType::I8 => f64::from(raw[0] as i8),
        ScalarType::U8 => f64::from(raw[0]),
        ScalarType::I16 => f64::from(i16::from_le_bytes([raw[0], raw[1]])),
        ScalarType::U16 => f64::from(u16::from_le_bytes([raw[0], raw[1]])),
        ScalarType::I32 => f64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        ScalarType::U32 => f64::from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        ScalarType::F32 => f64::from(f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        ScalarType::F64 => f64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]),
    }
}

fn int_from_le(raw: &[u8], typ: ScalarType) -> i64 {
    match typ {
        ScalarType::I8 => i64::from(raw[0] as i8),
        ScalarType::U8 => i64::from(raw[0]),
        ScalarType::I16 => i64::from(i16::from_le_bytes([raw[0], raw[1]])),
        ScalarType::U16 => i64::from(u16::from_le_bytes([raw[0], raw[1]])),
        ScalarType::I32 => i64::from(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        ScalarType::U32 => i64::from(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])),
        ScalarType::F32 | ScalarType::F64 => 0,
    }
}

fn skip_row(source: &mut Source<'_>, element: &Element) -> Result<()> {
    for prop in &element.props {
        match prop.kind {
            PropKind::Scalar(typ) => {
                source.scalar(typ)?;
            }
            PropKind::List { count, item } => {
                let count = source.integer(count)?;
                if count < 0 {
                    return Err(Error::msg(format!(
                        "PLY list property {:?} has negative length {count}",
                        prop.name
                    )));
                }
                let count = usize::try_from(count)
                    .map_err(|_| Error::msg("PLY list length does not fit in memory"))?;
                if count > MAX_ELEMENT_COUNT {
                    return Err(Error::msg(format!(
                        "PLY list property {:?} length {count} exceeds the {MAX_ELEMENT_COUNT} limit",
                        prop.name
                    )));
                }
                for _ in 0..count {
                    // The PLY spec (Turk 1998) allows any numerical type for a
                    // list item; only counts and vertex indices must be
                    // integers. Skip an unknown list by reading each item as a
                    // scalar, as scalar properties already are above.
                    source.scalar(item)?;
                }
            }
        }
    }
    Ok(())
}

fn row_error(element: &str, row: usize, error: Error) -> Error {
    Error::msg(format!("PLY element {element:?} row {row}: {error}"))
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

/// Parse a PLY file from memory.
pub fn read_ply_bytes(bytes: &[u8]) -> Result<PlyMesh> {
    let (header, data_offset) = parse_header(bytes)?;
    let mut source = Source::new(header.format, &bytes[data_offset..])?;

    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut normals: Vec<[f64; 3]> = Vec::new();
    let mut has_normals = false;
    let mut polygons: Vec<(usize, Vec<usize>)> = Vec::new();

    for element in &header.elements {
        match element.name.as_str() {
            "vertex" => {
                // validate_header guarantees x/y/z and either all or none of nx/ny/nz.
                has_normals = element.scalar("nx").is_some();
                let reserve = element.count.min(1_048_576);
                vertices.reserve(reserve);
                if has_normals {
                    normals.reserve(reserve);
                }
                for row in 0..element.count {
                    let mut position = [0.0f64; 3];
                    let mut normal = [0.0f64; 3];
                    for prop in &element.props {
                        match prop.kind {
                            PropKind::Scalar(typ) => {
                                let value = source
                                    .scalar(typ)
                                    .map_err(|e| row_error("vertex", row, e))?;
                                match prop.name.as_str() {
                                    "x" => position[0] = value,
                                    "y" => position[1] = value,
                                    "z" => position[2] = value,
                                    "nx" => normal[0] = value,
                                    "ny" => normal[1] = value,
                                    "nz" => normal[2] = value,
                                    _ => {}
                                }
                            }
                            PropKind::List { count, item } => {
                                skip_list(&mut source, count, item)
                                    .map_err(|e| row_error("vertex", row, e))?;
                            }
                        }
                    }
                    if !position.iter().all(|c| c.is_finite()) {
                        return Err(Error::msg(format!(
                            "PLY vertex {row} is not finite: {position:?}"
                        )));
                    }
                    vertices.push(position);
                    if has_normals {
                        if !normal.iter().all(|c| c.is_finite()) {
                            return Err(Error::msg(format!(
                                "PLY vertex normal {row} is not finite: {normal:?}"
                            )));
                        }
                        normals.push(normal);
                    }
                }
            }
            "face" => {
                let (list_name, _count_type, item_type) = element.index_list().expect("validated");
                let list_name = list_name.to_string();
                for row in 0..element.count {
                    let mut polygon: Option<Vec<usize>> = None;
                    for prop in &element.props {
                        match prop.kind {
                            PropKind::Scalar(typ) => {
                                source.scalar(typ).map_err(|e| row_error("face", row, e))?;
                            }
                            PropKind::List { count, item } => {
                                let length = source
                                    .integer(count)
                                    .map_err(|e| row_error("face", row, e))?;
                                if length < 0 {
                                    return Err(Error::msg(format!(
                                        "PLY face {row} has negative list length {length}"
                                    )));
                                }
                                let length = usize::try_from(length).map_err(|_| {
                                    Error::msg(format!(
                                        "PLY face {row} list length does not fit in memory"
                                    ))
                                })?;
                                if length > MAX_FACE_VERTICES {
                                    return Err(Error::msg(format!(
                                        "PLY face {row} has {length} vertices, exceeding the \
                                         {MAX_FACE_VERTICES} limit"
                                    )));
                                }
                                if prop.name == list_name {
                                    if !item_type.is_integer() {
                                        return Err(Error::msg(format!(
                                            "PLY face list {list_name:?} must use integer indices"
                                        )));
                                    }
                                    let mut indices = Vec::with_capacity(length);
                                    for _ in 0..length {
                                        let index = source
                                            .integer(item)
                                            .map_err(|e| row_error("face", row, e))?;
                                        if index < 0 {
                                            return Err(Error::msg(format!(
                                                "PLY face {row} has negative vertex index {index}"
                                            )));
                                        }
                                        indices.push(usize::try_from(index).map_err(|_| {
                                            Error::msg(format!(
                                                "PLY face {row} vertex index {index} does not fit \
                                                 in memory"
                                            ))
                                        })?);
                                    }
                                    polygon = Some(indices);
                                } else {
                                    // Unknown face list (e.g. `property list
                                    // uchar float face_color`): any numerical
                                    // item type is legal, so skip it as scalar.
                                    for _ in 0..length {
                                        source
                                            .scalar(item)
                                            .map_err(|e| row_error("face", row, e))?;
                                    }
                                }
                            }
                        }
                    }
                    let polygon = polygon.ok_or_else(|| {
                        Error::msg(format!("PLY face {row} has no {list_name:?} list property"))
                    })?;
                    polygons.push((row, polygon));
                }
            }
            _ => {
                for row in 0..element.count {
                    skip_row(&mut source, element).map_err(|e| row_error(&element.name, row, e))?;
                }
            }
        }
    }

    let mut faces = Vec::new();
    for (row, polygon) in polygons {
        if polygon.len() < 3 {
            return Err(Error::msg(format!(
                "PLY face {row} has {} vertices; at least 3 are required",
                polygon.len()
            )));
        }
        for &index in &polygon {
            if index >= vertices.len() {
                return Err(Error::msg(format!(
                    "PLY face {row} references vertex {index}, but the mesh has {} vertices",
                    vertices.len()
                )));
            }
        }
        for k in 1..polygon.len() - 1 {
            let tri = [polygon[0], polygon[k], polygon[k + 1]];
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0] {
                return Err(Error::msg(format!(
                    "PLY face {row} is degenerate after fan triangulation: {tri:?}"
                )));
            }
            faces.push(tri);
        }
    }

    Ok(PlyMesh {
        vertices,
        normals: if has_normals { Some(normals) } else { None },
        faces,
    })
}

fn skip_list(source: &mut Source<'_>, count: ScalarType, item: ScalarType) -> Result<()> {
    let length = source.integer(count)?;
    if length < 0 {
        return Err(Error::msg(format!("PLY list has negative length {length}")));
    }
    let length = usize::try_from(length)
        .map_err(|_| Error::msg("PLY list length does not fit in memory"))?;
    if length > MAX_ELEMENT_COUNT {
        return Err(Error::msg(format!(
            "PLY list length {length} exceeds the {MAX_ELEMENT_COUNT} limit"
        )));
    }
    // Only the count is an integer; the PLY spec (Turk 1998) allows any
    // numerical type for the items, so read them as scalars and skip them.
    for _ in 0..length {
        source.scalar(item)?;
    }
    Ok(())
}

/// Read a PLY file from disk. Coordinates are returned exactly as stored.
pub fn read_ply_file(path: &Path) -> Result<PlyMesh> {
    let bytes = fs::read(path).map_err(|e| Error::InputUnreadable {
        path: path.to_path_buf(),
        msg: e.to_string(),
    })?;
    read_ply_bytes(&bytes).map_err(|e| Error::msg(format!("PLY `{}`: {e}", path.display())))
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

fn header_text(mesh: &PlyMesh, format: PlyFormat) -> String {
    let mut out = String::new();
    out.push_str("ply\n");
    let _ = writeln!(out, "format {} 1.0", format.tag());
    out.push_str("comment generated by abras mesh_io\n");
    let _ = writeln!(out, "element vertex {}", mesh.vertices.len());
    out.push_str("property float x\nproperty float y\nproperty float z\n");
    if mesh.normals.is_some() {
        out.push_str("property float nx\nproperty float ny\nproperty float nz\n");
    }
    let _ = writeln!(out, "element face {}", mesh.faces.len());
    out.push_str("property list uchar int vertex_indices\n");
    out.push_str("end_header\n");
    out
}

/// Serialize a mesh as PLY bytes in the selected encoding.
///
/// Vertices and normals are written as 32-bit floats; coordinates are not
/// rescaled or recentered.
pub fn write_ply_bytes(mesh: &PlyMesh, format: PlyFormat) -> Result<Vec<u8>> {
    mesh.validate()?;
    if mesh.vertices.len() > u32::MAX as usize {
        return Err(Error::msg(format!(
            "PLY writer supports at most {} vertices, got {}",
            u32::MAX,
            mesh.vertices.len()
        )));
    }
    for (i, vertex) in mesh.vertices.iter().enumerate() {
        if !vertex.iter().all(|&c| (c as f32).is_finite()) {
            return Err(Error::msg(format!(
                "PLY vertex {i} is outside the 32-bit float range: {vertex:?}"
            )));
        }
    }
    if let Some(normals) = &mesh.normals {
        for (i, normal) in normals.iter().enumerate() {
            if !normal.iter().all(|&c| (c as f32).is_finite()) {
                return Err(Error::msg(format!(
                    "PLY normal {i} is outside the 32-bit float range: {normal:?}"
                )));
            }
        }
    }
    for (i, face) in mesh.faces.iter().enumerate() {
        if face.iter().any(|&index| index > i32::MAX as usize) {
            return Err(Error::msg(format!(
                "PLY face {i} index exceeds the signed 32-bit PLY index range"
            )));
        }
    }
    let header = header_text(mesh, format);
    let mut out = header.into_bytes();
    match format {
        PlyFormat::Ascii => {
            let mut text = String::new();
            // PLY 1.0 requires one element per line, so a vertex's normals are appended to
            // its position line rather than written as a second record. The sabotage leg
            // restores the old two-line layout so the line-token test can be shown red.
            let normal_sep = if ascii_vertex_split_sabotage() {
                "\n"
            } else {
                " "
            };
            for (index, vertex) in mesh.vertices.iter().enumerate() {
                let _ = write!(
                    text,
                    "{} {} {}",
                    vertex[0] as f32, vertex[1] as f32, vertex[2] as f32
                );
                if let Some(normals) = &mesh.normals {
                    let normal = normals[index];
                    let _ = write!(
                        text,
                        "{normal_sep}{} {} {}",
                        normal[0] as f32, normal[1] as f32, normal[2] as f32
                    );
                }
                text.push('\n');
            }
            for face in &mesh.faces {
                let _ = writeln!(text, "3 {} {} {}", face[0], face[1], face[2]);
            }
            out.extend_from_slice(text.as_bytes());
        }
        PlyFormat::BinaryLittleEndian => {
            for (index, vertex) in mesh.vertices.iter().enumerate() {
                for coord in vertex {
                    out.extend_from_slice(&(*coord as f32).to_le_bytes());
                }
                if let Some(normals) = &mesh.normals {
                    for coord in &normals[index] {
                        out.extend_from_slice(&(*coord as f32).to_le_bytes());
                    }
                }
            }
            for face in &mesh.faces {
                out.push(3);
                for &index in face {
                    out.extend_from_slice(&(index as i32).to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Write a PLY file to disk.
pub fn write_ply_file(path: &Path, mesh: &PlyMesh, format: PlyFormat) -> Result<()> {
    let bytes = write_ply_bytes(mesh, format)?;
    fs::write(path, bytes)
        .map_err(|e| Error::msg(format!("cannot write PLY `{}`: {e}", path.display())))
}

// ---------------------------------------------------------------------------
// OBJ entry points
// ---------------------------------------------------------------------------

/// Parse `.obj` text through [`TriangleMesh::from_obj_str`].
///
/// The underlying loader rescales millimetre-scale meshes to metres and
/// recenters them; use the PLY functions when coordinates must be preserved.
pub fn read_obj_str(src: &str) -> Result<TriangleMesh> {
    TriangleMesh::from_obj_str(src)
}

/// Load an `.obj` file through [`TriangleMesh::from_obj_file`].
///
/// The underlying loader rescales millimetre-scale meshes to metres and
/// recenters them; use the PLY functions when coordinates must be preserved.
pub fn read_obj_file(path: &Path) -> Result<TriangleMesh> {
    TriangleMesh::from_obj_file(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> PlyMesh {
        PlyMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            normals: Some(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ]),
            faces: vec![[0, 1, 2], [0, 1, 3]],
        }
    }

    fn error_text(result: Result<PlyMesh>) -> String {
        result.expect_err("expected a PLY error").to_string()
    }

    #[test]
    fn ascii_roundtrip_is_exact() {
        let mesh = sample();
        let bytes = write_ply_bytes(&mesh, PlyFormat::Ascii).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.starts_with("ply\nformat ascii 1.0\n"), "{text}");
        assert!(text.contains("property float nx\n"), "{text}");
        let got = read_ply_bytes(&bytes).unwrap();
        assert_eq!(got, mesh);
    }

    #[test]
    fn ascii_writer_puts_a_whole_vertex_on_one_line() {
        // PLY 1.0 requires one element per line. The writer used to emit a vertex's normals
        // as a second line, which violates the format's element records.
        let mesh = sample();
        let bytes = write_ply_bytes(&mesh, PlyFormat::Ascii).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        let body = text
            .split_once("end_header\n")
            .expect("header terminator")
            .1;
        let mut lines = body.lines();
        let normals = mesh.normals.as_ref().expect("sample carries normals");
        for (i, vertex) in mesh.vertices.iter().enumerate() {
            let line = lines.next().expect("vertex line");
            let tokens: Vec<f32> = line
                .split_whitespace()
                .map(|t| t.parse().expect("numeric PLY token"))
                .collect();
            assert_eq!(
                tokens.len(),
                6,
                "vertex {i} line `{line}` must hold x y z nx ny nz on one line"
            );
            let want_pos: [f32; 3] = vertex.map(|c| c as f32);
            let want_normal: [f32; 3] = normals[i].map(|c| c as f32);
            assert_eq!(&tokens[..3], &want_pos, "vertex {i} position");
            assert_eq!(&tokens[3..], &want_normal, "vertex {i} normal");
        }
        for _ in &mesh.faces {
            let line = lines.next().expect("face line");
            assert_eq!(
                line.split_whitespace().count(),
                4,
                "face line `{line}` must be `3 i j k`"
            );
        }
        assert!(lines.next().is_none(), "no trailing ASCII records");

        // Without normals every vertex line is exactly the three position tokens.
        let mesh = PlyMesh {
            normals: None,
            ..sample()
        };
        let bytes = write_ply_bytes(&mesh, PlyFormat::Ascii).unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        let body = text
            .split_once("end_header\n")
            .expect("header terminator")
            .1;
        for (i, line) in body.lines().take(mesh.vertices.len()).enumerate() {
            assert_eq!(
                line.split_whitespace().count(),
                3,
                "vertex {i} line `{line}` must hold only x y z"
            );
        }
    }

    #[test]
    fn binary_roundtrip_is_exact() {
        let mesh = sample();
        let bytes = write_ply_bytes(&mesh, PlyFormat::BinaryLittleEndian).unwrap();
        let header_end = bytes
            .windows(b"end_header\n".len())
            .position(|w| w == b"end_header\n")
            .expect("header terminator")
            + b"end_header\n".len();
        let header = std::str::from_utf8(&bytes[..header_end]).expect("header is UTF-8");
        assert!(header.starts_with("ply\nformat binary_little_endian 1.0\n"));
        let got = read_ply_bytes(&bytes).unwrap();
        assert_eq!(got, mesh);
    }

    #[test]
    fn quad_is_fan_triangulated_deterministically() {
        let src = b"ply\n\
format ascii 1.0\n\
element vertex 4\n\
property float x\n\
property float y\n\
property float z\n\
element face 1\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0\n1 0 0\n1 1 0\n0 1 0\n\
4 0 1 2 3\n";
        let mesh = read_ply_bytes(src).unwrap();
        assert_eq!(mesh.faces, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(mesh.normals, None);
    }

    #[test]
    fn reads_double_precision_vertices() {
        let src = b"ply\nformat ascii 1.0\n\
element vertex 1\n\
property double x\nproperty double y\nproperty double z\n\
end_header\n0.1 0.2 0.3\n";
        let mesh = read_ply_bytes(src).unwrap();
        assert_eq!(mesh.vertices, vec![[0.1, 0.2, 0.3]]);
    }

    #[test]
    fn unknown_elements_and_properties_are_skipped() {
        let src = b"ply\n\
format ascii 1.0\n\
element vertex 3\n\
property float x\n\
property float y\n\
property float z\n\
property float quality\n\
element edge 1\n\
property int vertex1\n\
property int vertex2\n\
element face 1\n\
property uchar flags\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0 0.5\n1 0 0 0.5\n0 1 0 0.5\n\
0 1\n\
7 3 0 1 2\n";
        let mesh = read_ply_bytes(src).unwrap();
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.faces, vec![[0, 1, 2]]);
    }

    /// Turk 1998 allows any numerical type for a list item; only the count and
    /// `vertex_indices` must be integers. A spec-conforming float/double item
    /// list on an unknown vertex property, an unknown element, or an unknown
    /// face property must be parsed and skipped, not rejected with "list
    /// counts and indices must be integers".
    #[test]
    fn spec_conforming_float_list_items_are_skipped() {
        let src = b"ply\n\
format ascii 1.0\n\
element vertex 3\n\
property float x\n\
property float y\n\
property float z\n\
property list uchar float texcoord\n\
element edge 1\n\
property list uchar double weights\n\
element face 1\n\
property list uchar float face_color\n\
property list uchar int vertex_indices\n\
end_header\n\
0 0 0 2 0.25 0.75\n\
1 0 0 2 0.5 0.5\n\
0 1 0 2 0.125 0.875\n\
2 0.5 1.5\n\
2 0.9 0.1 3 0 1 2\n";
        let mesh = read_ply_bytes(src).unwrap();
        assert_eq!(
            mesh.vertices,
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(mesh.faces, vec![[0, 1, 2]]);
        assert_eq!(mesh.normals, None);
    }

    #[test]
    fn rejects_big_endian_binary() {
        let src = b"ply\nformat binary_big_endian 1.0\nelement vertex 1\n\
property float x\nproperty float y\nproperty float z\nend_header\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("binary_big_endian"), "{err}");
    }

    #[test]
    fn rejects_bad_magic() {
        let src = b"not_ply\nformat ascii 1.0\nend_header\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("PLY") || err.contains("ply"), "{err}");
    }

    #[test]
    fn header_directives_reject_trailing_tokens() {
        // Every structured header line refuses extra fields; the magic line must too
        // (`ply nonsense` was silently accepted while `format ... trailing` was not).
        let magic = b"ply nonsense\nformat ascii 1.0\nelement vertex 1\n\
property float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n";
        let err = error_text(read_ply_bytes(magic));
        assert!(err.contains("extra fields"), "{err}");

        let format = b"ply\nformat ascii 1.0 trailing\nelement vertex 0\n\
property float x\nproperty float y\nproperty float z\nend_header\n";
        let err = error_text(read_ply_bytes(format));
        assert!(err.contains("extra fields"), "{err}");

        let element = b"ply\nformat ascii 1.0\nelement vertex 0 7\n\
property float x\nproperty float y\nproperty float z\nend_header\n";
        let err = error_text(read_ply_bytes(element));
        assert!(err.contains("extra fields"), "{err}");

        let repeated_magic = b"ply\nply\nformat ascii 1.0\nelement vertex 0\n\
property float x\nproperty float y\nproperty float z\nend_header\n";
        let err = error_text(read_ply_bytes(repeated_magic));
        assert!(err.contains("first header line"), "{err}");
    }

    /// The sabotage predicate is affirmative-only: exactly `1` or `true` enables a leg, so
    /// a gate or profiling matrix that exports every sabotage flag as `0` (or empty/false)
    /// cannot silently disable the PLY header guards.
    #[test]
    fn sabotage_flags_require_an_explicit_affirmative() {
        for disabled in [
            None,
            Some(""),
            Some("0"),
            Some("false"),
            Some("no"),
            Some("2"),
        ] {
            assert!(
                !sabotage_flag_enabled(disabled),
                "{disabled:?} must not enable a sabotage leg"
            );
        }
        for enabled in [Some("1"), Some("true")] {
            assert!(
                sabotage_flag_enabled(enabled),
                "{enabled:?} must enable a sabotage leg"
            );
        }
    }

    #[test]
    fn rejects_missing_end_header() {
        let src = b"ply\nformat ascii 1.0\nelement vertex 0\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("end_header"), "{err}");
    }

    #[test]
    fn rejects_missing_position_property() {
        let src = b"ply\nformat ascii 1.0\nelement vertex 0\n\
property float x\nproperty float y\nend_header\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("\"z\""), "{err}");
    }

    #[test]
    fn rejects_partial_normals() {
        let src = b"ply\nformat ascii 1.0\nelement vertex 0\n\
property float x\nproperty float y\nproperty float z\n\
property float nx\nend_header\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("nx"), "{err}");
    }

    #[test]
    fn rejects_face_index_out_of_range() {
        let src = b"ply\nformat ascii 1.0\n\
element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
element face 1\nproperty list uchar int vertex_indices\n\
end_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 9\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("vertex 9"), "{err}");
    }

    #[test]
    fn rejects_degenerate_face() {
        let src = b"ply\nformat ascii 1.0\n\
element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
element face 1\nproperty list uchar int vertex_indices\n\
end_header\n0 0 0\n1 0 0\n0 1 0\n3 0 0 1\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("degenerate"), "{err}");
    }

    #[test]
    fn rejects_face_with_too_few_vertices() {
        let src = b"ply\nformat ascii 1.0\n\
element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
element face 1\nproperty list uchar int vertex_indices\n\
end_header\n0 0 0\n1 0 0\n0 1 0\n2 0 1\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("at least 3"), "{err}");
    }

    #[test]
    fn rejects_non_finite_vertex() {
        let src = b"ply\nformat ascii 1.0\n\
element vertex 1\nproperty float x\nproperty float y\nproperty float z\n\
end_header\nnan 0 0\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("not finite"), "{err}");
    }

    #[test]
    fn rejects_truncated_binary_data() {
        let mesh = PlyMesh {
            vertices: vec![[1.0, 2.0, 3.0]],
            normals: None,
            faces: Vec::new(),
        };
        let mut bytes = write_ply_bytes(&mesh, PlyFormat::BinaryLittleEndian).unwrap();
        bytes.pop();
        let err = error_text(read_ply_bytes(&bytes));
        assert!(err.contains("truncated"), "{err}");
    }

    #[test]
    fn empty_meshes_and_reordered_elements_roundtrip() {
        // An empty mesh is legal and round-trips in both encodings.
        for format in [PlyFormat::Ascii, PlyFormat::BinaryLittleEndian] {
            let bytes = write_ply_bytes(&PlyMesh::default(), format).unwrap();
            assert_eq!(read_ply_bytes(&bytes).unwrap(), PlyMesh::default());
        }
        // Normals declared for zero vertices must survive as Some(empty), not collapse to None.
        let empty_normals = PlyMesh {
            vertices: Vec::new(),
            normals: Some(Vec::new()),
            faces: Vec::new(),
        };
        let bytes = write_ply_bytes(&empty_normals, PlyFormat::Ascii).unwrap();
        assert_eq!(
            read_ply_bytes(&bytes).unwrap().normals,
            Some(Vec::new()),
            "an all-or-none nx/ny/nz declaration must be preserved for an empty vertex element"
        );

        // The face element may precede the vertex element: face indices are checked after
        // every element is read, not against a then-empty vertex list.
        let src = b"ply\nformat ascii 1.0\n\
element face 1\nproperty list uchar int vertex_indices\n\
element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
end_header\n3 0 1 2\n0 0 0\n1 0 0\n0 1 0\n";
        let mesh = read_ply_bytes(src).unwrap();
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.faces, vec![[0, 1, 2]]);
    }

    #[test]
    fn rejects_truncated_binary_face_list() {
        // Cutting bytes from the final face's index list must report truncation (the
        // existing truncated-body test only exercises the vertex records).
        let mut bytes = write_ply_bytes(&sample(), PlyFormat::BinaryLittleEndian).unwrap();
        bytes.truncate(bytes.len() - 2);
        let err = error_text(read_ply_bytes(&bytes));
        assert!(err.contains("truncated"), "{err}");
    }

    #[test]
    fn rejects_float_list_count_type() {
        let src = b"ply\nformat ascii 1.0\n\
element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
element face 0\nproperty list float int vertex_indices\nend_header\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("must be an integer"), "{err}");
    }

    #[test]
    fn rejects_out_of_range_integer_property() {
        let src = b"ply\nformat ascii 1.0\n\
element vertex 3\nproperty float x\nproperty float y\nproperty float z\n\
property uchar quality\n\
end_header\n0 0 0 300\n1 0 0 1\n0 1 0 1\n";
        let err = error_text(read_ply_bytes(src));
        assert!(err.contains("outside the range"), "{err}");
    }

    #[test]
    fn writer_rejects_inconsistent_normals() {
        let mut mesh = sample();
        mesh.normals = Some(vec![[0.0, 0.0, 1.0]]);
        let err = write_ply_bytes(&mesh, PlyFormat::Ascii)
            .unwrap_err()
            .to_string();
        assert!(err.contains("normals for"), "{err}");
    }

    #[test]
    fn writer_rejects_out_of_f32_range() {
        let mut mesh = sample();
        mesh.vertices[0][0] = 1.0e300;
        let err = write_ply_bytes(&mesh, PlyFormat::Ascii)
            .unwrap_err()
            .to_string();
        assert!(err.contains("32-bit float range"), "{err}");
    }

    #[test]
    fn writer_rejects_out_of_range_face() {
        let mut mesh = sample();
        mesh.faces.push([0, 1, 99]);
        let err = write_ply_bytes(&mesh, PlyFormat::Ascii)
            .unwrap_err()
            .to_string();
        assert!(err.contains("references vertex 99"), "{err}");
    }

    #[test]
    fn ply_conversion_preserves_units_and_origin() {
        // A 3-metre-scale mesh must pass through unchanged: no mm->m rescale and
        // no recentering, unlike the OBJ loader.
        let mesh = PlyMesh {
            vertices: vec![
                [10.0, 20.0, 30.0],
                [3010.0, 20.0, 30.0],
                [10.0, 3020.0, 30.0],
                [10.0, 20.0, 3030.0],
            ],
            normals: None,
            faces: vec![[0, 1, 2], [0, 1, 3]],
        };
        let converted = mesh.to_triangle_mesh().unwrap();
        assert_eq!(converted.vertices, mesh.vertices);
        assert_eq!(converted.faces, mesh.faces);

        let bytes = write_ply_bytes(&mesh, PlyFormat::BinaryLittleEndian).unwrap();
        let roundtripped = read_ply_bytes(&bytes).unwrap().to_triangle_mesh().unwrap();
        assert_eq!(roundtripped.vertices, mesh.vertices);
    }

    #[test]
    fn obj_wrapper_matches_triangle_mesh_loader() {
        let src = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n\
f 1 2 3\nf 1 2 4\nf 1 3 4\nf 2 3 4\n";
        let wrapped = read_obj_str(src).unwrap();
        let direct = TriangleMesh::from_obj_str(src).unwrap();
        assert_eq!(wrapped.vertices, direct.vertices);
        assert_eq!(wrapped.faces, direct.faces);
    }
}

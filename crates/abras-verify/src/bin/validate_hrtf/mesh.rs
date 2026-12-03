//! Minimal PLY reader for the HUTUBS head mesh and its BEM-decimated form.
//!
//! The core crate's `TriangleMesh::from_obj_str` deliberately recentres and
//! auto-scales a mesh, which would move the head relative to the SOFA source
//! coordinates. The validation harness therefore reads the PLY in its stored
//! frame and builds `TriangleMesh` directly from the public fields.
//!
//! Supported PLY layouts: `binary_little_endian` and `binary_big_endian` with
//! scalar vertex properties (`x`, `y`, `z` as any of char/short/int/float/
//! double) and triangular face lists. ASCII PLY is rejected by name rather than
//! silently misread. Extra scalar properties are skipped, so a writer adding
//! normals or colours stays readable.

use abras_core::bem::{BemMeshStats, TriangleMesh};
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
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
}

enum Property {
    Scalar {
        name: String,
        ty: Scalar,
    },
    List {
        count: Scalar,
        item: Scalar,
        name: String,
    },
}

struct Element {
    name: String,
    count: usize,
    properties: Vec<Property>,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    off: usize,
    endian: Endian,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self
            .off
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| format!("PLY body truncated at byte {}", self.off))?;
        let s = &self.bytes[self.off..end];
        self.off = end;
        Ok(s)
    }

    fn scalar(&mut self, ty: Scalar) -> Result<f64, String> {
        let raw = self.take(ty.size())?;
        let v = match ty {
            Scalar::I8 => raw[0] as i8 as f64,
            Scalar::U8 => raw[0] as f64,
            Scalar::I16 => {
                let a = [raw[0], raw[1]];
                (match self.endian {
                    Endian::Little => i16::from_le_bytes(a),
                    Endian::Big => i16::from_be_bytes(a),
                }) as f64
            }
            Scalar::U16 => {
                let a = [raw[0], raw[1]];
                (match self.endian {
                    Endian::Little => u16::from_le_bytes(a),
                    Endian::Big => u16::from_be_bytes(a),
                }) as f64
            }
            Scalar::I32 => {
                let a = [raw[0], raw[1], raw[2], raw[3]];
                (match self.endian {
                    Endian::Little => i32::from_le_bytes(a),
                    Endian::Big => i32::from_be_bytes(a),
                }) as f64
            }
            Scalar::U32 => {
                let a = [raw[0], raw[1], raw[2], raw[3]];
                (match self.endian {
                    Endian::Little => u32::from_le_bytes(a),
                    Endian::Big => u32::from_be_bytes(a),
                }) as f64
            }
            Scalar::F32 => {
                let a = [raw[0], raw[1], raw[2], raw[3]];
                (match self.endian {
                    Endian::Little => f32::from_le_bytes(a),
                    Endian::Big => f32::from_be_bytes(a),
                }) as f64
            }
            Scalar::F64 => {
                let mut a = [0u8; 8];
                a.copy_from_slice(raw);
                match self.endian {
                    Endian::Little => f64::from_le_bytes(a),
                    Endian::Big => f64::from_be_bytes(a),
                }
            }
        };
        Ok(v)
    }
}

/// Read a PLY file into a triangle mesh in its stored coordinate frame.
pub fn read_ply(path: &Path) -> Result<TriangleMesh, String> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("{}: cannot read mesh: {e}", path.display()))?;
    let hdr_marker = b"end_header";
    let hdr_pos = bytes
        .windows(hdr_marker.len())
        .position(|w| w == hdr_marker)
        .ok_or_else(|| format!("{}: not a PLY file (no end_header)", path.display()))?;
    let body_start = bytes[hdr_pos..]
        .iter()
        .position(|&b| b == b'\n')
        .map(|p| hdr_pos + p + 1)
        .ok_or_else(|| format!("{}: unterminated PLY header", path.display()))?;
    let header = std::str::from_utf8(&bytes[..hdr_pos])
        .map_err(|_| format!("{}: PLY header is not UTF-8", path.display()))?;

    let mut endian = None;
    let mut elements: Vec<Element> = Vec::new();
    for line in header.lines() {
        let line = line.trim();
        let mut it = line.split_whitespace();
        match it.next() {
            Some("ply") | Some("comment") | Some("obj_info") | None => {}
            Some("format") => {
                endian = Some(match it.next() {
                    Some("binary_little_endian") => Endian::Little,
                    Some("binary_big_endian") => Endian::Big,
                    Some("ascii") => {
                        return Err(format!(
                            "{}: ASCII PLY is not supported; export binary PLY",
                            path.display()
                        ));
                    }
                    other => {
                        return Err(format!(
                            "{}: unsupported PLY format {other:?}",
                            path.display()
                        ));
                    }
                });
            }
            Some("element") => {
                let name = it
                    .next()
                    .ok_or_else(|| format!("{}: malformed element line", path.display()))?;
                let count: usize = it
                    .next()
                    .and_then(|s| s.parse().ok())
                    .ok_or_else(|| format!("{}: malformed element count", path.display()))?;
                elements.push(Element {
                    name: name.to_string(),
                    count,
                    properties: Vec::new(),
                });
            }
            Some("property") => {
                let elem = elements
                    .last_mut()
                    .ok_or_else(|| format!("{}: property before element", path.display()))?;
                let kind = it
                    .next()
                    .ok_or_else(|| format!("{}: malformed property line", path.display()))?;
                if kind == "list" {
                    let count = it
                        .next()
                        .and_then(Scalar::parse)
                        .ok_or_else(|| format!("{}: bad list count type", path.display()))?;
                    let item = it
                        .next()
                        .and_then(Scalar::parse)
                        .ok_or_else(|| format!("{}: bad list item type", path.display()))?;
                    let name = it
                        .next()
                        .ok_or_else(|| format!("{}: list property needs a name", path.display()))?;
                    elem.properties.push(Property::List {
                        count,
                        item,
                        name: name.to_string(),
                    });
                } else {
                    let ty = Scalar::parse(kind).ok_or_else(|| {
                        format!("{}: unsupported property type {kind:?}", path.display())
                    })?;
                    let name = it.next().ok_or_else(|| {
                        format!("{}: scalar property needs a name", path.display())
                    })?;
                    elem.properties.push(Property::Scalar {
                        name: name.to_string(),
                        ty,
                    });
                }
            }
            Some(other) => {
                return Err(format!(
                    "{}: unsupported PLY header keyword {other:?}",
                    path.display()
                ));
            }
        }
    }
    let endian =
        endian.ok_or_else(|| format!("{}: PLY header has no format line", path.display()))?;
    let mut cur = Cursor {
        bytes: &bytes,
        off: body_start,
        endian,
    };
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut faces: Vec<[usize; 3]> = Vec::new();
    for elem in &elements {
        for _ in 0..elem.count {
            let mut xyz = [0.0_f64; 3];
            for prop in &elem.properties {
                match prop {
                    Property::Scalar { name, ty } => {
                        let v = cur.scalar(*ty)?;
                        match (elem.name.as_str(), name.as_str()) {
                            ("vertex", "x") => xyz[0] = v,
                            ("vertex", "y") => xyz[1] = v,
                            ("vertex", "z") => xyz[2] = v,
                            _ => {}
                        }
                    }
                    Property::List { count, item, name } => {
                        let n = cur.scalar(*count)?;
                        if !(0.0..=1e6).contains(&n) {
                            return Err(format!("{}: implausible list length {n}", path.display()));
                        }
                        let n = n as usize;
                        if elem.name == "face" && name == "vertex_indices" {
                            if n != 3 {
                                return Err(format!(
                                    "{}: face with {n} vertices; only triangles are supported",
                                    path.display()
                                ));
                            }
                            let mut idx = [0usize; 3];
                            for slot in &mut idx {
                                let v = cur.scalar(*item)?;
                                if v < 0.0 || v.fract() != 0.0 {
                                    return Err(format!(
                                        "{}: bad vertex index {v}",
                                        path.display()
                                    ));
                                }
                                *slot = v as usize;
                            }
                            faces.push(idx);
                        } else {
                            for _ in 0..n {
                                cur.scalar(*item)?;
                            }
                        }
                    }
                }
            }
            if elem.name == "vertex" {
                vertices.push(xyz);
            }
        }
    }
    if vertices.is_empty() || faces.is_empty() {
        return Err(format!("{}: PLY has no vertices or faces", path.display()));
    }
    for f in &faces {
        if f.iter().any(|&i| i >= vertices.len()) {
            return Err(format!(
                "{}: face index out of range ({} vertices)",
                path.display(),
                vertices.len()
            ));
        }
    }
    Ok(TriangleMesh { vertices, faces })
}

/// Mesh quality summary used by the harness before any solve.
pub struct MeshReport {
    pub stats: BemMeshStats,
    pub oriented: bool,
}

/// Signed volume of the surface in six-volume units, the same criterion
/// `TriangleMesh::orient_outward` uses. The winding number at the bounding-box
/// centre is not a valid orientation test: on a closed but non-convex mesh (a
/// tetrahedron, say) that centre can lie outside the solid, where the winding
/// number is an exact zero whose floating-point residue has either sign. Using
/// it both re-oriented correctly wound meshes by noise and left inward-wound
/// non-convex meshes undetected.
fn signed_volume6(mesh: &TriangleMesh) -> f64 {
    let mut vol = 0.0;
    for &[i, j, k] in &mesh.faces {
        let a = mesh.vertices[i];
        let b = mesh.vertices[j];
        let c = mesh.vertices[k];
        vol += a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
    }
    vol
}

pub fn report(mesh: &mut TriangleMesh, c_m_s: f64) -> MeshReport {
    let mut stats = mesh.stats(c_m_s);
    let oriented = if orientation_winding_sabotage() {
        // Pre-fix behaviour: decide from the winding number at the bbox centre.
        if stats.center_winding < 0.0 {
            mesh.orient_outward();
            stats = mesh.stats(c_m_s);
            true
        } else {
            false
        }
    } else if signed_volume6(mesh) < 0.0 {
        mesh.orient_outward();
        stats = mesh.stats(c_m_s);
        true
    } else {
        false
    };
    let report = MeshReport { stats, oriented };
    // Post-condition: a claimed re-orientation must leave positive signed volume.
    debug_assert!(!report.oriented || signed_volume6(mesh) >= 0.0);
    report
}

/// Test-only switch that restores the pre-fix winding-at-centre orientation
/// test so the regression test can be shown to discriminate. Only the explicit
/// values `1`/`true` enable it.
#[cfg(test)]
fn orientation_winding_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_MESH_ORIENT_WINDING").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(not(test))]
fn orientation_winding_sabotage() -> bool {
    false
}

/// BEM requires a closed surface: an open mesh produces a solve that is
/// numerically defined but physically meaningless, so every harness target
/// that includes this module refuses it instead of reporting levels that were
/// never a measurement.
pub fn require_watertight(stats: &BemMeshStats) -> Result<(), String> {
    if stats.is_watertight || watertight_sabotage() {
        Ok(())
    } else {
        Err(format!(
            "mesh is not watertight ({} boundary edges); BEM requires a closed surface",
            stats.boundary_edges
        ))
    }
}

/// Test-only switch that disables the watertight gate so its test can be shown
/// to discriminate. Only the explicit values `1`/`true` enable it.
#[cfg(test)]
fn watertight_sabotage() -> bool {
    matches!(
        std::env::var("ABRAS_SABOTAGE_MESH_WATERTIGHT").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(not(test))]
fn watertight_sabotage() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open_mesh() -> TriangleMesh {
        TriangleMesh {
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            faces: vec![[0, 1, 2]],
        }
    }

    fn closed_mesh() -> TriangleMesh {
        TriangleMesh {
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            faces: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
        }
    }

    /// A BEM solve on an open surface is numerically defined but physically
    /// meaningless; both harnesses must refuse it, not report its levels.
    /// Sabotage: `ABRAS_SABOTAGE_MESH_WATERTIGHT=1` disables the gate and the
    /// open-mesh `is_err` assertion fails.
    #[test]
    fn open_mesh_is_rejected_and_closed_mesh_accepted() {
        let open = open_mesh().stats(343.0);
        assert!(!open.is_watertight, "fixture must be open");
        assert!(
            require_watertight(&open).is_err(),
            "an open mesh must be refused"
        );
        let closed = closed_mesh().stats(343.0);
        assert!(closed.is_watertight, "fixture must be closed");
        assert!(
            require_watertight(&closed).is_ok(),
            "a closed mesh must be accepted"
        );
    }

    fn scaled_tetra(scale: f64, inward: bool) -> TriangleMesh {
        let mut m = closed_mesh();
        for v in &mut m.vertices {
            for x in v.iter_mut() {
                *x *= scale;
            }
        }
        if inward {
            for f in &mut m.faces {
                f.swap(1, 2);
            }
        }
        m
    }

    /// A closed outward tetrahedron's bounding-box centre lies outside the
    /// solid, where the generalized winding number is an exact zero whose
    /// floating-point residue has either sign. Deciding orientation from it
    /// re-oriented a correctly wound mesh by noise and tripped the
    /// `center_winding >= 0` post-condition (observed as a panic in every BEM
    /// probe binary at 0.1 m scale). Orientation must come from the signed
    /// volume, the criterion `orient_outward` itself uses.
    ///
    /// The residue's sign is codegen noise, so the test searches a tiny vertex
    /// perturbation for a provably negative residue, measured with the same
    /// `stats()` call `report()` uses.
    /// Sabotage: `ABRAS_SABOTAGE_MESH_ORIENT_WINDING=1` restores the winding
    /// test and `report()` panics on this fixture.
    #[test]
    fn bbox_centre_outside_a_closed_mesh_does_not_break_orientation() {
        let mut found = None;
        'search: for vertex in 1..4 {
            for axis in 0..3 {
                for step in 1..=400 {
                    let mut m = scaled_tetra(0.1, false);
                    m.vertices[vertex][axis] += 1e-12 * step as f64;
                    let w = m.stats(343.0).center_winding;
                    if w < 0.0 && w > -1e-6 && signed_volume6(&m) > 0.0 {
                        found = Some(m);
                        break 'search;
                    }
                }
            }
        }
        let mut m = found.expect("no negative winding residue found; fixture search failed");
        let rep = report(&mut m, 343.0);
        assert!(
            !rep.oriented,
            "an outward tetrahedron must not be re-oriented"
        );
        assert!(signed_volume6(&m) > 0.0, "signed volume must stay positive");
    }

    /// The same tetrahedron wound inward must be flipped: the winding number at
    /// its outside bbox centre is zero for either winding, so the pre-fix
    /// criterion could never detect it.
    #[test]
    fn inward_closed_nonconvex_mesh_is_reoriented() {
        let mut m = scaled_tetra(0.1, true);
        assert!(signed_volume6(&m) < 0.0, "fixture must be inward-wound");
        let rep = report(&mut m, 343.0);
        assert!(rep.oriented, "an inward-wound mesh must be re-oriented");
        assert!(
            signed_volume6(&m) > 0.0,
            "signed volume must be positive after re-orientation"
        );
    }
}

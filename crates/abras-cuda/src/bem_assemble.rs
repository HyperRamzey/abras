//! W2-E: device assembly of the dense BEM double-layer matrix.
//!
//! The kernel (`kernels/bem_assemble.cu`) fills both `n x n` complex matrices from the
//! mesh's `3n` centroids, `3n` normals, `n` areas and `n` diagonal entries. The host
//! side ships exactly those arrays (`64 B/element`), the wavenumber `k` and the
//! adjoint flag; the matrix itself never crosses PCIe.
//!
//! Arithmetic contract: every non-trigonometric operation is an ordered IEEE-754
//! intrinsic in the association of the CPU reference (`helmholtz_dgreen_dny` +
//! `dense_matrix`), so it is bit-identical to the host. The only inexact operations
//! are `sin(kr)`/`cos(kr)`, computed by the module's self-contained ordered-op
//! Cody-Waite + fdlibm path (measured <= 1 ULP on the BEM envelope, <= 2 ULP over the
//! full `|kr| <= 2^20` reduction envelope for non-tiny results).
//!
//! This module is the opt-in path behind `ABRAS_BEM_DEVICE_ASSEMBLY=1`; the host
//! assembly (`AbrasCudaRuntime::bem_dense_operator`) remains the default and the
//! `matvec_exact` contract path.

/// Largest supported reduced argument `|k| * r` (2^20). The three-part Cody-Waite
/// reduction is exact for `n = rint(kr * 2/pi) <= 2^20`; beyond that the split parts
/// are no longer exact and the plan is rejected.
pub const BEM_ASSEMBLY_MAX_KR: f64 = 1_048_576.0;

/// Host-side plan for one dense BEM assembly (`n x n` entries).
///
/// `cen` and `nrm` are `3n` row-major `x,y,z`; `diag` is the exact solid-angle
/// diagonal that the kernel bit-copies onto `mat_re[i*n+i]` (with `mat_im = +0.0`).
#[derive(Debug, Clone)]
pub struct BemDenseAssemblyPlan {
    /// Element count (`n`); the matrices are `n * n`.
    pub n: usize,
    /// Wavenumber `k = 2*pi*f / c` (rad/m). May be zero (static limit).
    pub k: f64,
    /// `true` writes entry `[j*n + i]`, `false` writes `[i*n + j]`.
    pub adjoint: bool,
    /// Exact solid-angle diagonal, `n` entries.
    pub diag: Vec<f64>,
    /// Element centroids, `3n` entries.
    pub cen: Vec<f64>,
    /// Outward element normals, `3n` entries.
    pub nrm: Vec<f64>,
    /// Element areas, `n` entries.
    pub area: Vec<f64>,
}

impl BemDenseAssemblyPlan {
    /// Reject malformed plans and any plan outside the exact-reduction envelope.
    ///
    /// The envelope test uses the centroid bounding-box diagonal, an upper bound on every
    /// pairwise centroid distance, so `|k| * diagonal <= 2^20` proves every `|kr|` the
    /// kernel will evaluate is inside the reduction's exactness range.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.n;
        if n == 0 {
            return Err("bem assembly: n must be non-zero".into());
        }
        if n > i32::MAX as usize {
            return Err(format!(
                "bem assembly: n={n} exceeds the kernel's int indexing"
            ));
        }
        if self.cen.len() != 3 * n {
            return Err(format!(
                "bem assembly: cen has {} entries, expected 3n = {}",
                self.cen.len(),
                3 * n
            ));
        }
        if self.nrm.len() != 3 * n {
            return Err(format!(
                "bem assembly: nrm has {} entries, expected 3n = {}",
                self.nrm.len(),
                3 * n
            ));
        }
        if self.area.len() != n {
            return Err(format!(
                "bem assembly: area has {} entries, expected n = {n}",
                self.area.len()
            ));
        }
        if self.diag.len() != n {
            return Err(format!(
                "bem assembly: diag has {} entries, expected n = {n}",
                self.diag.len()
            ));
        }
        if !self.k.is_finite() {
            return Err(format!("bem assembly: k={} is not finite", self.k));
        }
        if self
            .cen
            .iter()
            .chain(self.nrm.iter())
            .chain(self.area.iter())
            .chain(self.diag.iter())
            .any(|v| !v.is_finite())
        {
            return Err("bem assembly: plan contains a non-finite value".into());
        }
        let diag = self.bbox_diagonal();
        let max_kr = self.k.abs() * diag;
        if max_kr > BEM_ASSEMBLY_MAX_KR {
            return Err(format!(
                "bem assembly: |k| * bbox_diagonal = {max_kr:e} exceeds the exact \
                 reduction envelope 2^20 = {BEM_ASSEMBLY_MAX_KR:e}; the plan is \
                 rejected rather than evaluated by an inexact reduction"
            ));
        }
        Ok(())
    }

    /// Centroid bounding-box diagonal (an upper bound on every pairwise distance).
    pub fn bbox_diagonal(&self) -> f64 {
        if self.cen.len() < 3 {
            return 0.0;
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in self.cen.as_chunks::<3>().0 {
            for (a, &v) in p.iter().enumerate() {
                lo[a] = lo[a].min(v);
                hi[a] = hi[a].max(v);
            }
        }
        let dx = hi[0] - lo[0];
        let dy = hi[1] - lo[1];
        let dz = hi[2] - lo[2];
        ((dx * dx) + (dy * dy) + (dz * dz)).sqrt()
    }
}

/// Test-only perturbations of the assembly kernel, compiled into a throwaway module
/// (same mechanism as [`crate::stn::StnSabotage`]). Production always uses
/// [`Self::None`]; no environment variable can switch these on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BemAssemblySabotage {
    /// Production kernel.
    None,
    /// Skip the `-area_j` scale.
    DropArea,
    /// Write the forward index in the adjoint leg.
    SwapAdjoint,
    /// Off-by-one quadrant in the ordered-op sincos.
    TrigQuadrant,
}

impl BemAssemblySabotage {
    pub(crate) fn define(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::DropArea => Some("#define ABRAS_SABOTAGE_BEM_ASSEMBLY_DROP_AREA 1\n"),
            Self::SwapAdjoint => Some("#define ABRAS_SABOTAGE_BEM_ASSEMBLY_SWAP_ADJOINT 1\n"),
            Self::TrigQuadrant => Some("#define ABRAS_SABOTAGE_BEM_ASSEMBLY_TRIG_QUADRANT 1\n"),
        }
    }
}

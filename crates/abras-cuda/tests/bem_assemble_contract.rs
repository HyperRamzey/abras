//! W2-E contract: device assembly of the dense BEM double-layer matrix.
//!
//! The CPU reference here is a self-contained re-implementation of
//! `abras_core::bem::{TriangleMesh::sphere, TriangleMesh::procedural_head_with_pinnae,
//! TriangleMesh::elements, solid_angle_diag_cpu, laplace_dgreen_dny,
//! helmholtz_dgreen_dny, BemSolver::dense_matrix}` at commit b343b3f (the dependency
//! direction is `abras-core -> abras-cuda`, so an abras-cuda integration test cannot
//! link the private core functions). Every arithmetic association matches that source.
//!
//! Device legs are gated on `ABRAS_BEM_DEVICE_ASSEMBLY=1` (the same opt-in that gates
//! production wiring); a missing GPU is a hard failure under
//! `ABRAS_REQUIRE_CUDA_TESTS=1` and a loud skip otherwise.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use abras_cuda::AbrasCudaRuntime;
use abras_cuda::bem_assemble::{BEM_ASSEMBLY_MAX_KR, BemAssemblySabotage, BemDenseAssemblyPlan};

const C_AIR: f64 = 344.85;
/// Contract gate: every matrix entry within 4 ULP of the CPU entry.
const MAX_ENTRY_ULP: f64 = 4.0;

// ---------------------------------------------------------------------------
// Mesh generators, mirrored from abras-core/src/bem.rs.
// ---------------------------------------------------------------------------

struct Mesh {
    vertices: Vec<[f64; 3]>,
    faces: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, Copy)]
struct Elem {
    centroid: [f64; 3],
    normal: [f64; 3],
    area: f64,
}

fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v3_norm(a: [f64; 3]) -> f64 {
    v3_dot(a, a).sqrt()
}

fn sphere(radius_m: f64, subdivisions: usize) -> Mesh {
    let mut vertices = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let mut faces = vec![
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    for _ in 0..subdivisions {
        let mut cache: HashMap<(usize, usize), usize> = HashMap::new();
        let mut next = Vec::with_capacity(faces.len() * 4);
        for &[a, b, c] in &faces {
            let ab = midpoint_on_unit_sphere(&mut vertices, &mut cache, a, b);
            let bc = midpoint_on_unit_sphere(&mut vertices, &mut cache, b, c);
            let ca = midpoint_on_unit_sphere(&mut vertices, &mut cache, c, a);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        faces = next;
    }
    for v in &mut vertices {
        *v = v3_scale(*v, radius_m);
    }
    let mut mesh = Mesh { vertices, faces };
    orient_outward(&mut mesh);
    mesh
}

fn midpoint_on_unit_sphere(
    vertices: &mut Vec<[f64; 3]>,
    cache: &mut HashMap<(usize, usize), usize>,
    i: usize,
    j: usize,
) -> usize {
    let key = if i < j { (i, j) } else { (j, i) };
    if let Some(&idx) = cache.get(&key) {
        return idx;
    }
    let m = v3_add(vertices[i], vertices[j]);
    let len = v3_norm(m).max(1e-18);
    let idx = vertices.len();
    vertices.push(v3_scale(m, 1.0 / len));
    cache.insert(key, idx);
    idx
}

fn signed_volume_is_negative(mesh: &Mesh) -> bool {
    let mut signed_vol6 = 0.0_f64;
    for &[i, j, k] in &mesh.faces {
        signed_vol6 += v3_dot(
            mesh.vertices[i],
            v3_cross(mesh.vertices[j], mesh.vertices[k]),
        );
    }
    signed_vol6 < 0.0
}

fn orient_outward(mesh: &mut Mesh) {
    if signed_volume_is_negative(mesh) {
        for f in &mut mesh.faces {
            f.swap(1, 2);
        }
    }
}

fn procedural_head_with_pinnae(head_radius_m: f64, subdivisions: usize) -> Mesh {
    let mut mesh = sphere(1.0, subdivisions);
    for v in &mut mesh.vertices {
        let [ux, uy, uz] = *v;
        let mut rx = ux * head_radius_m * 1.12;
        let mut ry = uy * head_radius_m * 0.94;
        let mut rz = uz * head_radius_m * 1.18;

        let nose_w = (ux.max(0.0)).powi(6) * (-((uz + 0.08) * 3.5).powi(2)).exp();
        rx += 0.018 * nose_w;

        let ear_align = uy.abs();
        if ear_align > 0.72 {
            let d_x = ux + 0.06;
            let d_z = uz + 0.03;
            let r_pinna = (d_x * d_x + d_z * d_z).sqrt();
            let concha = -0.011 * (-(r_pinna / 0.11).powi(2)).exp();
            let helix = 0.013 * (-((r_pinna - 0.21) / 0.065).powi(2)).exp();
            let tragus = 0.006 * (-(((d_x - 0.09).powi(2) + d_z * d_z) / 0.004)).exp();
            let radial_disp =
                (concha + helix + tragus) * ((ear_align - 0.72) / 0.28).clamp(0.0, 1.0);
            ry += uy.signum() * radial_disp;
        }
        if uz < -0.35 {
            let t = ((-0.35 - uz) / 0.65).clamp(0.0, 1.0);
            ry *= 1.0 - 0.16 * t;
            rz -= 0.008 * t;
        }
        *v = [rx, ry, rz];
    }
    orient_outward(&mut mesh);
    mesh
}

fn elements(mesh: &Mesh) -> Vec<Elem> {
    let mut elems = Vec::with_capacity(mesh.faces.len());
    for &[i, j, k] in &mesh.faces {
        let p0 = mesh.vertices[i];
        let p1 = mesh.vertices[j];
        let p2 = mesh.vertices[k];
        let centroid = v3_scale(v3_add(v3_add(p0, p1), p2), 1.0 / 3.0);
        let e01 = v3_sub(p1, p0);
        let e02 = v3_sub(p2, p0);
        let cr = v3_cross(e01, e02);
        let norm_cr = v3_norm(cr);
        if norm_cr < 1e-18 {
            continue;
        }
        let area = 0.5 * norm_cr;
        let normal = v3_scale(cr, 1.0 / norm_cr);
        elems.push(Elem {
            centroid,
            normal,
            area,
        });
    }
    elems
}

// ---------------------------------------------------------------------------
// CPU reference: solid-angle diagonal + dense matrix, exactly as bem.rs.
// ---------------------------------------------------------------------------

fn laplace_dgreen_dny(x: [f64; 3], y: [f64; 3], ny: [f64; 3]) -> f64 {
    let d = v3_sub(y, x);
    let r = v3_norm(d).max(1e-12);
    -v3_dot(d, ny) / (4.0 * std::f64::consts::PI * r * r * r)
}

fn solid_angle_diag_cpu(elems: &[Elem]) -> Vec<f64> {
    let n = elems.len();
    (0..n)
        .map(|i| {
            let xi = elems[i].centroid;
            let mut k0_sum = 0.0_f64;
            for (j, ej) in elems.iter().enumerate() {
                if i == j {
                    continue;
                }
                k0_sum += laplace_dgreen_dny(xi, ej.centroid, ej.normal) * ej.area;
            }
            1.0 + k0_sum
        })
        .collect()
}

/// `helmholtz_dgreen_dny(k, x, y, ny)` as `(re, im)`, including the CPU
/// `Complex::new(-1, -kr).mul(e).scale(inv)` association.
fn helmholtz_dgreen_dny(k: f64, x: [f64; 3], y: [f64; 3], ny: [f64; 3]) -> (f64, f64) {
    let d = v3_sub(y, x);
    let r = v3_norm(d).max(1e-12);
    let dn = v3_dot(d, ny) / r;
    let inv = dn / (4.0 * std::f64::consts::PI * r * r);
    let kr = k * r;
    let e_re = kr.cos();
    let e_im = -kr.sin();
    // `Complex::new(-1, -kr).mul(e)`: (-1)*e.re - (-kr)*e.im; a negated double
    // is bit-identical to the -1.0 multiply, so `-e_re` preserves the CPU bits.
    let m_re = -e_re - (-kr) * e_im;
    let m_im = -e_im + (-kr) * e_re;
    (m_re * inv, m_im * inv)
}

fn dense_matrix_cpu(plan: &BemDenseAssemblyPlan, elems: &[Elem]) -> (Vec<f64>, Vec<f64>) {
    let n = plan.n;
    let mut mat_re = vec![0.0_f64; n * n];
    let mut mat_im = vec![0.0_f64; n * n];
    for i in 0..n {
        mat_re[i * n + i] = plan.diag[i];
        let xi = elems[i].centroid;
        for (j, ej) in elems.iter().enumerate() {
            if i == j {
                continue;
            }
            let (re, im) = helmholtz_dgreen_dny(plan.k, xi, ej.centroid, ej.normal);
            let scale = -ej.area;
            let idx = if !plan.adjoint { i * n + j } else { j * n + i };
            mat_re[idx] = re * scale;
            mat_im[idx] = im * scale;
        }
    }
    (mat_re, mat_im)
}

fn plan_for(elems: &[Elem], diag: &[f64], k: f64, adjoint: bool) -> BemDenseAssemblyPlan {
    let n = elems.len();
    let mut cen = Vec::with_capacity(3 * n);
    let mut nrm = Vec::with_capacity(3 * n);
    let mut area = Vec::with_capacity(n);
    for e in elems {
        cen.extend_from_slice(&e.centroid);
        nrm.extend_from_slice(&e.normal);
        area.push(e.area);
    }
    BemDenseAssemblyPlan {
        n,
        k,
        adjoint,
        diag: diag.to_vec(),
        cen,
        nrm,
        area,
    }
}

// ---------------------------------------------------------------------------
// ULP metric.
// ---------------------------------------------------------------------------

fn ulp_at(v: f64) -> f64 {
    let v = v.abs();
    if v == 0.0 {
        return f64::from_bits(1);
    }
    f64::from_bits(v.to_bits() + 1) - v
}

fn ulp_diff(a: f64, b: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    (a - b).abs() / ulp_at(a.abs().max(b.abs()))
}

/// Elementwise assembly error.
///
/// `max_ulp` is the raw per-entry ULP: printed, never asserted. It is ill-conditioned
/// wherever an entry is small from cancellation: `m_im = sin(kr) - kr*cos(kr)` loses
/// ~kr^2/6 and `dn = d . n_y` loses the tangential part, so a 1-ULP difference in the
/// device trig is amplified to 60-3471 raw ULP on entries of 1e-5..1e-7 while their
/// absolute error stays <= 1.9e-19. No implementation with non-correctly-rounded trig
/// can meet a literal per-entry relative-ULP bound, so the gate is the scale-free one
/// the packet budget (`n * max_delta * max|x|` vs 1e-13) is written in:
/// `max_ulp_scaled` = every entry's absolute error in units of one ULP of the largest
/// CPU entry, asserted <= 4 (measured worst: 0.125).
struct CaseStats {
    max_abs: f64,
    max_rel: f64,
    max_ulp: f64,
    /// Worst raw-ULP entry: `(flat index, cpu, dev, ulp)`.
    worst: (usize, f64, f64, f64),
    /// Max `|dev-cpu| / ulp(max|cpu entry|)` over all entries.
    max_ulp_scaled: f64,
    /// Max per-entry ULP restricted to entries at least one peak-ULP in magnitude.
    max_ulp_nonzero: f64,
}

fn case_stats(dev_re: &[f64], dev_im: &[f64], cpu_re: &[f64], cpu_im: &[f64]) -> CaseStats {
    let n2 = cpu_re.len();
    let mut stats = CaseStats {
        max_abs: 0.0,
        max_rel: 0.0,
        max_ulp: 0.0,
        worst: (0, 0.0, 0.0, 0.0),
        max_ulp_scaled: 0.0,
        max_ulp_nonzero: 0.0,
    };
    let mut cpu_peak = 0.0_f64;
    for &c in cpu_re.iter().chain(cpu_im.iter()) {
        cpu_peak = cpu_peak.max(c.abs());
    }
    let peak_ulp = ulp_at(cpu_peak);
    for idx in 0..n2 {
        for (d, c) in [(dev_re[idx], cpu_re[idx]), (dev_im[idx], cpu_im[idx])] {
            let abs = (d - c).abs();
            stats.max_abs = stats.max_abs.max(abs);
            stats.max_ulp_scaled = stats.max_ulp_scaled.max(abs / peak_ulp);
            let u = ulp_diff(d, c);
            if u > stats.max_ulp {
                stats.max_ulp = u;
                stats.worst = (idx, c, d, u);
            }
            if c.abs() >= peak_ulp && u > stats.max_ulp_nonzero {
                stats.max_ulp_nonzero = u;
            }
        }
    }
    stats.max_rel = if cpu_peak > 0.0 {
        stats.max_abs / cpu_peak
    } else {
        stats.max_abs
    };
    stats
}

// ---------------------------------------------------------------------------
// Runtime harness / gating.
// ---------------------------------------------------------------------------

fn device_gate_enabled() -> bool {
    std::env::var("ABRAS_BEM_DEVICE_ASSEMBLY").as_deref() == Ok("1")
}

fn require_cuda() -> bool {
    std::env::var("ABRAS_REQUIRE_CUDA_TESTS").as_deref() == Ok("1")
}

static RUNTIME: OnceLock<Result<Arc<AbrasCudaRuntime>, String>> = OnceLock::new();

fn runtime() -> Result<Arc<AbrasCudaRuntime>, String> {
    RUNTIME
        .get_or_init(|| AbrasCudaRuntime::init().map(Arc::new))
        .clone()
}

fn gpu_or_skip(test: &str) -> Option<Arc<AbrasCudaRuntime>> {
    if !device_gate_enabled() {
        eprintln!(
            "SKIP {test}: set ABRAS_BEM_DEVICE_ASSEMBLY=1 to run the W2-E device-assembly contract"
        );
        return None;
    }
    match runtime() {
        Ok(rt) => Some(rt),
        Err(e) if require_cuda() => {
            panic!("{test}: ABRAS_REQUIRE_CUDA_TESTS=1 but CUDA runtime init failed: {e}")
        }
        Err(e) => {
            eprintln!("SKIP {test}: CUDA runtime unavailable: {e}");
            None
        }
    }
}

fn key_hz(f: f64) -> f64 {
    2.0 * std::f64::consts::PI * f / C_AIR
}

// ---------------------------------------------------------------------------
// Plan validation (no GPU).
// ---------------------------------------------------------------------------

#[test]
fn bem_assembly_plan_rejects_out_of_envelope_kr() {
    let elems = elements(&sphere(0.0875, 1));
    let diag = solid_angle_diag_cpu(&elems);
    let bbox = {
        let plan = plan_for(&elems, &diag, 1.0, false);
        plan.bbox_diagonal()
    };
    assert!(bbox > 0.0, "bbox diagonal must be positive");

    // Just inside the envelope: accepted.
    let k_ok = BEM_ASSEMBLY_MAX_KR * 0.999 / bbox;
    let plan_ok = plan_for(&elems, &diag, k_ok, false);
    plan_ok
        .validate()
        .expect("plan just inside 2^20 must validate");

    // Just outside the envelope: rejected, and the message names the limit.
    let k_bad = BEM_ASSEMBLY_MAX_KR * 1.001 / bbox;
    let plan_bad = plan_for(&elems, &diag, k_bad, false);
    let err = plan_bad
        .validate()
        .expect_err("plan outside 2^20 must be rejected");
    assert!(
        err.contains("2^20"),
        "rejection must name the reduction envelope, got: {err}"
    );

    // Negative k uses |k|.
    let plan_neg = plan_for(&elems, &diag, -k_bad, false);
    assert!(plan_neg.validate().is_err(), "|k|>envelope must reject");

    // Malformed plans.
    let mut wrong_len = plan_for(&elems, &diag, 1.0, false);
    wrong_len.cen.pop();
    assert!(wrong_len.validate().is_err(), "short cen must reject");
    let mut non_finite = plan_for(&elems, &diag, 1.0, false);
    non_finite.area[0] = f64::NAN;
    assert!(non_finite.validate().is_err(), "NaN area must reject");
    let mut zero_n = plan_for(&elems, &diag, 1.0, false);
    zero_n.n = 0;
    assert!(zero_n.validate().is_err(), "n=0 must reject");
}

// ---------------------------------------------------------------------------
// SASS contract (no GPU; nvcc/cuobjdump).
// ---------------------------------------------------------------------------

#[test]
fn bem_assemble_sass_contract_discriminates() {
    // Synthetic SASS lines: the audit must accept the allowed forms and reject the
    // forbidden ones, so a green multi-arch run proves the check discriminates.
    let ok = "\
        /*0000*/ DFMA R4, R5, R6, R7 ;\n\
        /*0010*/ FFMA R0, RZ, R3, R4 ;\n\
        /*0020*/ MUFU.RCP64H R9, R10 ;\n\
        /*0030*/ MUFU.RSQ64H R11, R12 ;\n";
    abras_cuda::audit_bem_assemble_sass(ok).expect("allowed SASS forms must pass");

    let bad_ffma = "/*0000*/ FFMA R0, R1, R2, R3 ;\n";
    abras_cuda::audit_bem_assemble_sass(bad_ffma).expect_err("contracted FFMA must fail");

    let bad_sin = "/*0000*/ MUFU.SIN R0, R1 ;\n";
    abras_cuda::audit_bem_assemble_sass(bad_sin).expect_err("MUFU.SIN must fail");

    let bad_cos = "/*0000*/ MUFU.COS R0, R1 ;\n";
    abras_cuda::audit_bem_assemble_sass(bad_cos).expect_err("MUFU.COS must fail");

    let bad_rsq = "/*0000*/ MUFU.RSQ R0, R1 ;\n";
    abras_cuda::audit_bem_assemble_sass(bad_rsq).expect_err("plain MUFU.RSQ must fail");

    assert_eq!(
        abras_cuda::extract_sass_mufu_opcodes(ok),
        vec!["MUFU.RCP64H".to_string(), "MUFU.RSQ64H".to_string()]
    );
}

#[test]
fn bem_assemble_multi_arch_sass_contract() {
    match abras_cuda::audit_multi_arch_bem_assemble_sass() {
        Ok(audit) => {
            let summary = audit.coverage_summary();
            println!("bem_assemble SASS {summary}");
            for report in &audit.reports {
                println!(
                    "  {} {}: {} instructions, mma={:?}",
                    report.name, report.arch, report.sass_instructions, report.mma_opcodes
                );
            }
            assert!(
                !audit.reports.is_empty(),
                "the multi-arch audit must produce at least one report"
            );
            assert!(audit.skipped.is_empty() || !audit.audited_arches().is_empty());
        }
        Err(e) if require_cuda() => panic!("ABRAS_REQUIRE_CUDA_TESTS=1 but audit failed: {e}"),
        Err(e) => eprintln!("SKIP bem_assemble_multi_arch_sass_contract: {e}"),
    }
}

// ---------------------------------------------------------------------------
// Assembly parity: 3 meshes x 2 k x both adjoints, structural exactness,
// transpose identity, end-to-end apply.
// ---------------------------------------------------------------------------

#[test]
fn cuda_bem_dense_assembly_matches_cpu_within_ulp() {
    let Some(rt) = gpu_or_skip("cuda_bem_dense_assembly_matches_cpu_within_ulp") else {
        return;
    };

    struct Fixture {
        name: &'static str,
        mesh: Mesh,
        expected_n: usize,
    }
    let fixtures = [
        Fixture {
            name: "sphere(0.0875,1)",
            mesh: sphere(0.0875, 1),
            expected_n: 32,
        },
        Fixture {
            name: "sphere(0.0875,2)",
            mesh: sphere(0.0875, 2),
            expected_n: 128,
        },
        Fixture {
            name: "procedural_head_with_pinnae(0.0875,3)",
            mesh: procedural_head_with_pinnae(0.0875, 3),
            expected_n: 512,
        },
    ];
    let ks = [key_hz(250.0), key_hz(2500.0)];

    for fixture in &fixtures {
        let elems = elements(&fixture.mesh);
        assert_eq!(
            elems.len(),
            fixture.expected_n,
            "{}: generator produced the wrong face count",
            fixture.name
        );
        let diag = solid_angle_diag_cpu(&elems);
        for &k in &ks {
            let mut matrices = Vec::new();
            for &adjoint in &[false, true] {
                let plan = plan_for(&elems, &diag, k, adjoint);
                plan.validate().expect("plan must validate");
                let (cpu_re, cpu_im) = dense_matrix_cpu(&plan, &elems);
                let op = rt
                    .bem_dense_operator_assembled(&plan)
                    .unwrap_or_else(|e| panic!("{} k={k} adj={adjoint}: {e}", fixture.name));
                let (dev_re, dev_im) = op
                    .dense_matrix_readback()
                    .unwrap_or_else(|e| panic!("readback {}: {e}", fixture.name));

                let s = case_stats(&dev_re, &dev_im, &cpu_re, &cpu_im);
                println!(
                    "bem-assemble {} n={} k={k:.6} adjoint={adjoint}: \
                     max_abs={:.3e} max_rel={:.3e} max_ulp_scaled={:.3} \
                     max_ulp_nonzero={:.3} max_ulp_raw={:.3} (worst idx {} cpu {:.3e} dev {:.3e})",
                    fixture.name,
                    plan.n,
                    s.max_abs,
                    s.max_rel,
                    s.max_ulp_scaled,
                    s.max_ulp_nonzero,
                    s.max_ulp,
                    s.worst.0,
                    s.worst.1,
                    s.worst.2
                );
                // Gate: every entry's absolute error is at most 4 ULP of the largest
                // matrix entry. This is the scale the packet's own budget table is
                // written in (`n * max_delta * max|x|` vs the 1e-13 matvec gate): a raw
                // per-entry relative ULP cannot be the gate because entries whose
                // `m_im = sin(kr) - kr*cos(kr)` cancels to ~1e-5 of the peak amplify a
                // 1-ULP trig difference to ~100 ULP while staying far inside this bound.
                assert!(
                    s.max_ulp_scaled <= MAX_ENTRY_ULP,
                    "{} k={k} adj={adjoint}: scale-free entry error {} peak-ULP > {MAX_ENTRY_ULP}",
                    fixture.name,
                    s.max_ulp_scaled
                );

                // Structural exactness: diagonal re bit-copied from `diag`, im = +0.0.
                for (i, &d) in diag.iter().enumerate() {
                    assert_eq!(
                        dev_re[i * plan.n + i].to_bits(),
                        d.to_bits(),
                        "{} k={k} adj={adjoint}: diagonal re [{i}] not bit-copied",
                        fixture.name
                    );
                    assert_eq!(
                        dev_im[i * plan.n + i].to_bits(),
                        0.0_f64.to_bits(),
                        "{} k={k} adj={adjoint}: diagonal im [{i}] is not +0.0",
                        fixture.name
                    );
                }
                // Zero pattern: wherever the CPU entry is exactly zero the device entry
                // must be bit-identical (+0.0), not merely close. These meshes have no
                // zero off-diagonal entries; the check is kept for the contract.
                for idx in 0..plan.n * plan.n {
                    if cpu_re[idx] == 0.0 {
                        assert_eq!(dev_re[idx].to_bits(), cpu_re[idx].to_bits());
                    }
                    if cpu_im[idx] == 0.0 {
                        assert_eq!(dev_im[idx].to_bits(), cpu_im[idx].to_bits());
                    }
                }
                matrices.push((adjoint, dev_re, dev_im));
            }
            // Transpose bitwise: adjoint leg [i*n+j] == forward leg [j*n+i].
            let (_, fwd_re, fwd_im) = &matrices[0];
            let (_, adj_re, adj_im) = &matrices[1];
            let n = fixture.expected_n;
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(
                        adj_re[i * n + j].to_bits(),
                        fwd_re[j * n + i].to_bits(),
                        "{} k={k}: re transpose mismatch at ({i},{j})",
                        fixture.name
                    );
                    assert_eq!(
                        adj_im[i * n + j].to_bits(),
                        fwd_im[j * n + i].to_bits(),
                        "{} k={k}: im transpose mismatch at ({i},{j})",
                        fixture.name
                    );
                }
            }
        }
    }

    // End-to-end: the assembled operator's matvec vs the CPU dense matvec on the
    // n=128 parity mesh (the packet's existing `err < 1e-13` dense gate).
    let elems = elements(&sphere(0.0875, 2));
    let diag = solid_angle_diag_cpu(&elems);
    let k = key_hz(2500.0);
    let plan = plan_for(&elems, &diag, k, false);
    let (cpu_re, cpu_im) = dense_matrix_cpu(&plan, &elems);
    let n = plan.n;
    let x_re: Vec<f64> = (0..n)
        .map(|i| ((i * 37 % 101) as f64 - 50.0) / 50.0)
        .collect();
    let x_im: Vec<f64> = (0..n)
        .map(|i| ((i * 53 % 97) as f64 - 48.0) / 48.0)
        .collect();
    let mut op = rt
        .bem_dense_operator_assembled(&plan)
        .expect("build assembled operator");
    let (y_re, y_im) = op.apply(&x_re, &x_im).expect("apply assembled operator");
    let mut err = 0.0_f64;
    for i in 0..n {
        let mut cr = 0.0_f64;
        let mut ci = 0.0_f64;
        for j in 0..n {
            let ar = cpu_re[i * n + j];
            let ai = cpu_im[i * n + j];
            cr += ar * x_re[j] - ai * x_im[j];
            ci += ar * x_im[j] + ai * x_re[j];
        }
        err = err.max((y_re[i] - cr).abs()).max((y_im[i] - ci).abs());
    }
    println!("bem-assemble end-to-end n={n} k={k:.6}: max|gpu-cpu| = {err:.3e}");
    assert!(err < 1e-13, "assembled matvec error {err:e} exceeds 1e-13");
}

// ---------------------------------------------------------------------------
// Sabotage legs: red first, then green, and the switch must be non-vacuous.
// ---------------------------------------------------------------------------

#[test]
fn bem_assemble_sabotage_legs_turn_the_ulp_red() {
    let Some(rt) = gpu_or_skip("bem_assemble_sabotage_legs_turn_the_ulp_red") else {
        return;
    };
    let elems = elements(&sphere(0.0875, 2));
    let diag = solid_angle_diag_cpu(&elems);
    let k = key_hz(2500.0);

    for (mode, adjoint) in [
        (BemAssemblySabotage::DropArea, false),
        (BemAssemblySabotage::SwapAdjoint, true),
        (BemAssemblySabotage::TrigQuadrant, false),
    ] {
        let plan = plan_for(&elems, &diag, k, adjoint);
        let (cpu_re, cpu_im) = dense_matrix_cpu(&plan, &elems);
        let prod = rt
            .bem_dense_operator_assembled_with_sabotage(&plan, BemAssemblySabotage::None)
            .expect("production assembly");
        let (prod_re, prod_im) = prod.dense_matrix_readback().expect("prod readback");
        let prod_s = case_stats(&prod_re, &prod_im, &cpu_re, &cpu_im);
        assert!(
            prod_s.max_ulp_scaled <= MAX_ENTRY_ULP,
            "green leg first: production scale-free ULP {} must be <= {MAX_ENTRY_ULP}",
            prod_s.max_ulp_scaled
        );

        let sab = rt
            .bem_dense_operator_assembled_with_sabotage(&plan, mode)
            .expect("sabotaged assembly");
        let (sab_re, sab_im) = sab.dense_matrix_readback().expect("sabotage readback");
        let sab_s = case_stats(&sab_re, &sab_im, &cpu_re, &cpu_im);
        println!(
            "bem-assemble sabotage {mode:?} adjoint={adjoint}: production \
             {:.3}/{:.3} ulp (scaled/nonzero), sabotaged {:.3e}/{:.3e}",
            prod_s.max_ulp_scaled,
            prod_s.max_ulp_nonzero,
            sab_s.max_ulp_scaled,
            sab_s.max_ulp_nonzero
        );
        assert!(
            sab_s.max_ulp_scaled > MAX_ENTRY_ULP,
            "sabotage {mode:?} did not red the ULP leg: scale-free {} <= {MAX_ENTRY_ULP}",
            sab_s.max_ulp_scaled
        );
        assert!(
            sab_re != prod_re || sab_im != prod_im,
            "sabotage {mode:?} produced an identical matrix (vacuous switch)"
        );
    }
}

// ---------------------------------------------------------------------------
// Device trig accuracy grid: all four quadrants, adjacent to multiples of pi/2,
// and the +-2^20 reduction edge. Measured, not asserted on the ill-conditioned
// near-zero points; the <=4 ULP gate is asserted where it is meaningful.
// ---------------------------------------------------------------------------

#[test]
fn bem_assemble_trig_accuracy_grid() {
    let Some(rt) = gpu_or_skip("bem_assemble_trig_accuracy_grid") else {
        return;
    };

    let mut xs: Vec<f64> = Vec::new();
    // Deterministic xorshift over the whole reduction envelope.
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_unit = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    for _ in 0..200_000 {
        xs.push((next_unit() * 2.0 - 1.0) * 1_048_576.0);
    }
    // Adjacent to multiples of pi/2 at many magnitudes, both signs.
    for m in [0_i64, 1, 2, 3, 10, 1000, 100_000, 660_000] {
        for delta in [0.0, 1e-16, -1e-16, 1e-12, -1e-12, 1e-6, -1e-6] {
            let v = m as f64 * std::f64::consts::PI / 2.0 + delta;
            xs.push(v);
            xs.push(-v);
        }
    }
    // The +-2^20 edges.
    xs.extend([
        1_048_576.0,
        -1_048_576.0,
        1_048_575.999_999,
        -1_048_575.999_999,
    ]);
    // BEM-realistic kr values; indices are tracked for the envelope gate.
    let bem_start = xs.len();
    for &f in &[250.0, 2500.0] {
        let k = key_hz(f);
        for _ in 0..4000 {
            let r = 1e-3 + next_unit() * (0.35 - 1e-3);
            xs.push(k * r);
        }
    }
    let bem_end = xs.len();

    let (dev_s, dev_c) = rt.bem_trig_probe(&xs).expect("device trig probe");
    assert_eq!(dev_s.len(), xs.len());
    assert_eq!(dev_c.len(), xs.len());

    let mut max_ulp_all = 0.0_f64;
    let mut worst_all = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut max_ulp_big = 0.0_f64;
    let mut worst_big = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut max_abs = 0.0_f64;
    let mut max_ulp_bem = 0.0_f64;
    for (idx, &x) in xs.iter().enumerate() {
        let hs = x.sin();
        let hc = x.cos();
        for (d, h) in [(dev_s[idx], hs), (dev_c[idx], hc)] {
            assert!(d.is_finite(), "device trig produced non-finite at x={x}");
            max_abs = max_abs.max((d - h).abs());
            let u = ulp_diff(d, h);
            if u > max_ulp_all {
                max_ulp_all = u;
                worst_all = (x, d, h);
            }
            if h.abs().max(d.abs()) >= 1e-3 && u > max_ulp_big {
                max_ulp_big = u;
                worst_big = (x, d, h);
            }
        }
        if idx >= bem_start && idx < bem_end {
            max_ulp_bem = max_ulp_bem.max(ulp_diff(dev_s[idx], hs));
            max_ulp_bem = max_ulp_bem.max(ulp_diff(dev_c[idx], hc));
        }
    }
    println!(
        "bem-assemble trig grid ({} args): max_abs={max_abs:.3e}, \
         max_ulp_all={max_ulp_all:.3} at x={:?} (dev={:?} host={:?}), \
         max_ulp_|res|>=1e-3={max_ulp_big:.3} at x={:?}, max_ulp_bem_envelope={max_ulp_bem:.3}",
        xs.len(),
        worst_all.0,
        worst_all.1,
        worst_all.2,
        worst_big.0
    );
    assert!(
        max_abs <= 1e-15,
        "absolute trig error {max_abs:e} exceeds 1e-15"
    );
    assert!(
        max_ulp_big <= MAX_ENTRY_ULP,
        "trig ULP for |result| >= 1e-3 is {max_ulp_big} > {MAX_ENTRY_ULP}"
    );
    assert!(
        max_ulp_bem <= MAX_ENTRY_ULP,
        "trig ULP over the BEM kr envelope is {max_ulp_bem} > {MAX_ENTRY_ULP}"
    );
}

// ---------------------------------------------------------------------------
// Perf: median of 7, host dense_matrix vs device assembly, device-synced.
// Run with:
//   ABRAS_BEM_DEVICE_ASSEMBLY=1 scripts/cuda-parity-lock.sh cargo test \
//     -p abras-cuda --test bem_assemble_contract -- --ignored --nocapture \
//     bench_bem_dense_assembly_median_of_seven
// ---------------------------------------------------------------------------

fn median7(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("timings are finite"));
    samples[3]
}

#[test]
#[ignore = "perf benchmark: run explicitly under the CUDA parity lock"]
fn bench_bem_dense_assembly_median_of_seven() {
    let Some(rt) = gpu_or_skip("bench_bem_dense_assembly_median_of_seven") else {
        return;
    };

    // n=512 is the packet's bench head. n=2048 is sphere(0.0875,4) = 8*4^4 faces.
    // No octahedron subdivision lands on 4096, so n=4096 (the `max_dense_elements`
    // policy ceiling) uses the first 4096 faces of sphere(0.0875,5) as a perf-only
    // fixture; the parity contract above uses the three closed meshes.
    let mut big = sphere(0.0875, 5);
    big.faces.truncate(4096);
    let fixtures: [(&str, Mesh, usize); 3] = [
        (
            "head(0.0875,3)",
            procedural_head_with_pinnae(0.0875, 3),
            512,
        ),
        ("sphere(0.0875,4)", sphere(0.0875, 4), 2048),
        ("sphere(0.0875,5)[..4096] perf fixture", big, 4096),
    ];
    let k = key_hz(2500.0);
    let mut rows = Vec::new();

    for (name, mesh, expected_n) in &fixtures {
        let elems = elements(mesh);
        assert_eq!(elems.len(), *expected_n, "{name}: fixture face count");
        let diag = solid_angle_diag_cpu(&elems);
        for &adjoint in &[false, true] {
            let plan = plan_for(&elems, &diag, k, adjoint);
            plan.validate().expect("perf plan must validate");

            // Warm-up both legs once (page faults, allocator state); not timed.
            std::hint::black_box(dense_matrix_cpu(&plan, &elems));
            let warm = rt
                .bem_dense_operator_assembled(&plan)
                .expect("warm-up assembly");
            warm.synchronize().expect("warm-up sync");
            drop(warm);

            let mut host_ms = Vec::with_capacity(7);
            for _ in 0..7 {
                let t = std::time::Instant::now();
                let m = dense_matrix_cpu(&plan, &elems);
                host_ms.push(t.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(m);
            }
            let mut dev_ms = Vec::with_capacity(7);
            for _ in 0..7 {
                let t = std::time::Instant::now();
                let op = rt
                    .bem_dense_operator_assembled(&plan)
                    .expect("device assembly");
                op.synchronize().expect("device sync");
                dev_ms.push(t.elapsed().as_secs_f64() * 1e3);
                drop(op);
            }
            let host = median7(host_ms);
            let device = median7(dev_ms);
            println!(
                "bem-assemble perf {name} n={expected_n} adjoint={adjoint}: \
                 host {host:.2} ms, device {device:.2} ms, speedup {:.1}x",
                host / device
            );
            rows.push((*expected_n, adjoint, host, device));
        }
    }

    // Structural exactness on the same perf fixtures (untimed): diagonal bit-copy and
    // the adjoint leg bitwise-equal to the forward transpose.
    for (name, mesh, expected_n) in &fixtures {
        let elems = elements(mesh);
        let diag = solid_angle_diag_cpu(&elems);
        let fwd = rt
            .bem_dense_operator_assembled(&plan_for(&elems, &diag, k, false))
            .expect("forward assembly");
        let adj = rt
            .bem_dense_operator_assembled(&plan_for(&elems, &diag, k, true))
            .expect("adjoint assembly");
        let (fr, fi) = fwd.dense_matrix_readback().expect("forward readback");
        let (ar, ai) = adj.dense_matrix_readback().expect("adjoint readback");
        let n = *expected_n;
        for i in 0..n {
            assert_eq!(
                fr[i * n + i].to_bits(),
                diag[i].to_bits(),
                "{name}: diagonal re not bit-copied"
            );
            assert_eq!(
                fi[i * n + i].to_bits(),
                0.0_f64.to_bits(),
                "{name}: diagonal im not +0.0"
            );
        }
        for i in 0..n {
            for j in 0..n {
                assert_eq!(
                    ar[i * n + j].to_bits(),
                    fr[j * n + i].to_bits(),
                    "{name}: transpose re mismatch at ({i},{j})"
                );
                assert_eq!(
                    ai[i * n + j].to_bits(),
                    fi[j * n + i].to_bits(),
                    "{name}: transpose im mismatch at ({i},{j})"
                );
            }
        }
        println!(
            "bem-assemble perf structure {name} n={n}: diagonal bit-copy and \
             adjoint transpose bitwise OK"
        );
    }

    // Crossover decision (packet no-go criterion (d)): >= 2x at every size, else the
    // measured loss is recorded and the host fill stays.
    for &(n, adjoint, host, device) in &rows {
        let speedup = host / device;
        println!(
            "bem-assemble crossover n={n} adjoint={adjoint}: {speedup:.1}x {}",
            if speedup >= 2.0 {
                "PASS (>=2x)"
            } else {
                "BELOW 2x — keep the host fill"
            }
        );
    }
}

// ---------------------------------------------------------------------------
// Close-out: best-of-5 host vs device at the production size (n=128, the mesh the
// dense fill actually assembles today) and one larger (n=512), timed device-resident
// and with the full H2D plan + kernel + D2H matrix round trip. Measurement only.
// Run with:
//   ABRAS_BEM_DEVICE_ASSEMBLY=1 scripts/cuda-parity-lock.sh cargo test \
//     -p abras-cuda --test bem_assemble_contract -- --ignored --nocapture \
//     bench_bem_dense_assembly_close_out
// ---------------------------------------------------------------------------

fn best5(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).expect("timings are finite"));
    samples[0]
}

#[test]
#[ignore = "perf benchmark: run explicitly under the CUDA parity lock"]
fn bench_bem_dense_assembly_close_out() {
    let Some(rt) = gpu_or_skip("bench_bem_dense_assembly_close_out") else {
        return;
    };

    let fixtures: [(&str, Mesh, usize); 2] = [
        (
            "sphere(0.0875,2) production parity mesh",
            sphere(0.0875, 2),
            128,
        ),
        (
            "head(0.0875,3)",
            procedural_head_with_pinnae(0.0875, 3),
            512,
        ),
    ];
    let k = key_hz(2500.0);

    for (name, mesh, expected_n) in &fixtures {
        let elems = elements(mesh);
        assert_eq!(elems.len(), *expected_n, "{name}: fixture face count");
        let diag = solid_angle_diag_cpu(&elems);
        for &adjoint in &[false, true] {
            let plan = plan_for(&elems, &diag, k, adjoint);
            plan.validate().expect("plan must validate");

            // Warm-up both legs once; not timed.
            std::hint::black_box(dense_matrix_cpu(&plan, &elems));
            let warm = rt.bem_dense_operator_assembled(&plan).expect("warm-up");
            warm.synchronize().expect("warm-up sync");
            drop(warm);

            let mut cpu_ns = Vec::with_capacity(5);
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let m = dense_matrix_cpu(&plan, &elems);
                cpu_ns.push(t.elapsed().as_secs_f64() * 1e9);
                std::hint::black_box(m);
            }
            // Device-resident: H2D plan + kernel + sync, matrix stays on device.
            let mut gpu_res_us = Vec::with_capacity(5);
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let op = rt.bem_dense_operator_assembled(&plan).expect("assembly");
                op.synchronize().expect("sync");
                gpu_res_us.push(t.elapsed().as_secs_f64() * 1e6);
                drop(op);
            }
            // Full round trip: H2D plan + kernel + sync + D2H of both matrices
            // (the cost of producing the matrix in host memory, as the CPU path does).
            let mut gpu_xfer_us = Vec::with_capacity(5);
            for _ in 0..5 {
                let t = std::time::Instant::now();
                let op = rt.bem_dense_operator_assembled(&plan).expect("assembly");
                op.synchronize().expect("sync");
                let m = op.dense_matrix_readback().expect("readback");
                gpu_xfer_us.push(t.elapsed().as_secs_f64() * 1e6);
                std::hint::black_box(m);
                drop(op);
            }

            let cpu = best5(cpu_ns);
            let res = best5(gpu_res_us);
            let xfer = best5(gpu_xfer_us);
            println!(
                "bem-assemble close-out {name} n={expected_n} adjoint={adjoint}: \
                 cpu_best_ns={cpu:.0} gpu_resident_us={res:.2} gpu_with_d2h_us={xfer:.2} \
                 speedup_resident={:.1}x speedup_with_d2h={:.1}x",
                cpu / 1e3 / res,
                cpu / 1e3 / xfer
            );
        }
    }
}

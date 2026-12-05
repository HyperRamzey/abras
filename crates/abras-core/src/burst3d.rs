//! Handheld 6-Frame 50MP Burst 3D Physics Fusion:
//! - **Forster, Carlone, Dellaert & Scaramuzza (IEEE TRO 2017)** On-Manifold `SO(3)` IMU Preintegration
//! - **OIS Hall-Sensor Rolling-Shutter Principal-Point Trajectory** (`(cx(y), cy(y))` per scanline)
//! - **Wronski et al. (ACM SIGGRAPH 2019) + OISSR (Pan et al., ACM MM 2022)**: Zero-Demosaicing
//!   Anisotropic Kernel Regression Multi-Frame Super-Resolution directly from 6 unmerged `GBRG` frames
//! - **DoCam (Pan et al., ACM MobiCom 2022) + Shakes on a Plane (Chugunov et al., CVPR 2022/2023)**:
//!   Sub-Millimeter Micro-Baseline Depth from Natural Hand Tremor + OIS Lens Travel
//! - **Chugunov, Shustin, Yan, Lei & Heide (CVPR 2024)**: diffuse/specular layer separation
//!   by a robust lower-quantile consensus across the aligned burst, stripping oily ear-skin
//!   specular glare.

use crate::dng::{CfaPattern, ImuAccelSample, ImuGyroSample, OisSample};

// ============================================================================
// 1. Exact SO(3) Lie Group Math & Forster (IEEE TRO 2017) IMU Preintegration
// ============================================================================

/// 3×3 rotation matrix stored in row-major order.
pub type Mat3 = [[f64; 3]; 3];

pub const MAT3_ID: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut c = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    c
}

#[inline]
pub fn mat3_transpose(a: &Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
pub fn mat3_vec(a: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

#[inline]
pub fn skew(w: [f64; 3]) -> Mat3 {
    [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
}

/// Exact Rodrigues exponential map `Exp(phi) in SO(3)` with Taylor guard for `|phi| < 1e-7`.
pub fn so3_exp(phi: [f64; 3]) -> Mat3 {
    let theta2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2];
    let theta = theta2.sqrt();
    let k = skew(phi);
    let k2 = mat3_mul(&k, &k);
    let (a, b) = if theta < 1e-7 {
        (1.0 - theta2 / 6.0, 0.5 - theta2 / 24.0)
    } else {
        (theta.sin() / theta, (1.0 - theta.cos()) / theta2)
    };
    let mut r = MAT3_ID;
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] += a * k[i][j] + b * k2[i][j];
        }
    }
    r
}

/// Exact `SO(3)` logarithm `Log(R) -> phi in R^3` (rotation vector, radians,
/// `|phi| <= pi`), robust at both ends of the principal domain.
///
/// Away from `theta = pi` the skew part `v = (R - R^T) / 2 = sin(theta) * axis`
/// carries the axis. Near `pi` that vector collapses to rounding noise, so the axis
/// is recovered from the symmetric part
/// `(R + R^T) / 2 = cos(theta) I + (1 - cos(theta)) * axis axis^T` instead, and the
/// angle comes from `atan2(|v|, cos(theta))` — `d(acos)/dc = -1/sin(theta)` turns one
/// ulp of trace noise into ~`1e-8 rad` of angle error at `pi - 1e-8` and into pure
/// noise at `pi - 1e-12`.
pub fn so3_log(r: &Mat3) -> [f64; 3] {
    if let Some(legacy) = so3_log_legacy_override(r) {
        return legacy;
    }

    let cos_t = (((r[0][0] + r[1][1] + r[2][2]) - 1.0) * 0.5).clamp(-1.0, 1.0);
    let v = [
        0.5 * (r[2][1] - r[1][2]),
        0.5 * (r[0][2] - r[2][0]),
        0.5 * (r[1][0] - r[0][1]),
    ];
    let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let theta = s.atan2(cos_t);

    if cos_t > -0.9 {
        // theta < 2.69 rad, so sin(theta) > 0.436 and `v` resolves the axis to
        // full precision. `s == 0` with `cos_t > 0` is the identity; without the
        // shortcut `theta / s` would be `0 / 0`.
        if s == 0.0 && !so3_log_identity_sabotage() {
            return [0.0, 0.0, 0.0];
        }
        let scale = theta / s;
        return [v[0] * scale, v[1] * scale, v[2] * scale];
    }

    // theta near pi: project the symmetric part onto the axis outer product.
    // `1 - cos_t >= 1.9` here, so this is well conditioned even at theta = pi.
    let denom = 1.0 - cos_t;
    let mut outer = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let sym = 0.5 * (r[i][j] + r[j][i]);
            outer[i][j] = (sym - if i == j { cos_t } else { 0.0 }) / denom;
        }
    }
    // `outer` is `axis axis^T`, whose largest diagonal entry is >= 1/3, so the
    // chosen column divides by a component of magnitude >= 1/sqrt(3).
    let mut k = 0;
    for i in 1..3 {
        if outer[i][i] > outer[k][k] {
            k = i;
        }
    }
    let pivot = outer[k][k].max(0.0).sqrt();
    let mut axis = [
        outer[0][k] / pivot,
        outer[1][k] / pivot,
        outer[2][k] / pivot,
    ];
    let axis_norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    axis[0] /= axis_norm;
    axis[1] /= axis_norm;
    axis[2] /= axis_norm;
    // Keep the branch the skew part selects while it still carries a direction
    // (theta just below pi vs just above); at exactly pi both signs are valid.
    if axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2] < 0.0 {
        axis = [-axis[0], -axis[1], -axis[2]];
    }
    [theta * axis[0], theta * axis[1], theta * axis[2]]
}

/// Pre-fix `acos`/`sin(theta)` logarithm body, kept test-only as the red leg for
/// `so3_log_is_accurate_at_and_around_pi` (`ABRAS_SABOTAGE_SO3_LOG_NEAR_PI=1`).
#[cfg(test)]
fn so3_log_legacy_acos(r: &Mat3) -> [f64; 3] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let cos_t = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    let theta = cos_t.acos();
    let v = [
        0.5 * (r[2][1] - r[1][2]),
        0.5 * (r[0][2] - r[2][0]),
        0.5 * (r[1][0] - r[0][1]),
    ];
    if theta < 1e-7 {
        let scale = 1.0 + theta * theta / 6.0;
        [v[0] * scale, v[1] * scale, v[2] * scale]
    } else {
        let scale = theta / theta.sin().max(1e-12);
        [v[0] * scale, v[1] * scale, v[2] * scale]
    }
}

/// Preintegrated `SO(3)` IMU state between two timestamps `(t_i, t_j)` (Forster et al., IEEE TRO 2017).
#[derive(Debug, Clone, Copy)]
pub struct ImuPreintegration {
    pub dt_s: f64,
    pub delta_r: Mat3,
    pub delta_v: [f64; 3],
    pub delta_p: [f64; 3],
    pub samples_used: usize,
}

/// Raw preintegration result plus the time-weighted mean specific force in frame-0 axes.
struct RawImuPreintegration {
    dt_s: f64,
    delta_r: Mat3,
    delta_v: [f64; 3],
    delta_p: [f64; 3],
    samples_used: usize,
    /// `(1/T) * integral R_0k * (f_k - b_a) dt`, expressed in frame-0 body axes.
    /// For a camera at rest this is the accelerometer rest reading: it points **opposite**
    /// physical gravity and has magnitude `9.81 m/s^2`.
    mean_specific_force: [f64; 3],
}

/// Run the Forster (IEEE TRO 2017) integration once, recording both the navigation state and
/// the specific-force mean used for gravity estimation.
fn preintegrate_raw(
    gyro: &[ImuGyroSample],
    accel: &[ImuAccelSample],
    t_start_ns: i64,
    t_end_ns: i64,
) -> RawImuPreintegration {
    let mut delta_r = MAT3_ID;
    let mut delta_v = [0.0_f64; 3];
    let mut delta_p = [0.0_f64; 3];
    let mut sf_sum = [0.0_f64; 3];
    let mut total_dt = 0.0_f64;
    let mut used = 0usize;

    if gyro.len() < 2 || t_end_ns <= t_start_ns {
        return RawImuPreintegration {
            dt_s: 0.0,
            delta_r,
            delta_v,
            delta_p,
            samples_used: 0,
            mean_specific_force: [0.0; 3],
        };
    }

    for k in 0..(gyro.len() - 1) {
        let t0 = gyro[k].t_ns.max(t_start_ns);
        let t1 = gyro[k + 1].t_ns.min(t_end_ns);
        if t1 <= t0 {
            continue;
        }
        let dt = ((t1 - t0) as f64) * 1e-9;
        // Midpoint angular velocity minus drift bias. The sabotage leg integrates the
        // uncalibrated samples (test-only; see `burst_imu_bias_sabotage`).
        let (wx, wy, wz) = if burst_imu_bias_sabotage() {
            (
                0.5 * (gyro[k].wx + gyro[k + 1].wx),
                0.5 * (gyro[k].wy + gyro[k + 1].wy),
                0.5 * (gyro[k].wz + gyro[k + 1].wz),
            )
        } else {
            (
                0.5 * ((gyro[k].wx - gyro[k].bx) + (gyro[k + 1].wx - gyro[k + 1].bx)),
                0.5 * ((gyro[k].wy - gyro[k].by) + (gyro[k + 1].wy - gyro[k + 1].by)),
                0.5 * ((gyro[k].wz - gyro[k].bz) + (gyro[k + 1].wz - gyro[k + 1].bz)),
            )
        };

        // Sample matched accelerometer (nearest in time)
        let t_mid = t0 + (t1 - t0) / 2;
        let a_body = sample_accel_nearest(accel, t_mid);
        // `delta_r` is R_0k (maps a vector expressed in frame-k body axes into frame 0).
        let a_rot = mat3_vec(&delta_r, a_body);

        for c in 0..3 {
            delta_p[c] += delta_v[c] * dt + 0.5 * a_rot[c] * dt * dt;
            delta_v[c] += a_rot[c] * dt;
            sf_sum[c] += a_rot[c] * dt;
        }
        let step_r = so3_exp([wx * dt, wy * dt, wz * dt]);
        delta_r = mat3_mul(&delta_r, &step_r);
        total_dt += dt;
        used += 1;
    }

    let mean_specific_force = if total_dt > 1e-9 {
        [
            sf_sum[0] / total_dt,
            sf_sum[1] / total_dt,
            sf_sum[2] / total_dt,
        ]
    } else {
        [0.0; 3]
    };
    RawImuPreintegration {
        dt_s: total_dt,
        delta_r,
        delta_v,
        delta_p,
        samples_used: used,
        mean_specific_force,
    }
}

/// Perform exact On-Manifold `SO(3)` IMU Preintegration across `[t_start_ns, t_end_ns]`
/// subtracting uncalibrated sensor drift biases `(bx, by, bz)` at each 500 Hz sample.
///
/// This is the **raw** Forster preintegration: its `delta_v`/`delta_p` integrate the measured
/// specific force, so they contain the gravity term `-0.5 * g * T^2`. For a 0.3 s handheld
/// burst that is ~44 cm of fictitious translation. Metric micro-baselines must use
/// [`preintegrate_imu_manifold_with_gravity`] with the gravity estimate from
/// [`estimate_gravity_body0`].
pub fn preintegrate_imu_manifold(
    gyro: &[ImuGyroSample],
    accel: &[ImuAccelSample],
    t_start_ns: i64,
    t_end_ns: i64,
) -> ImuPreintegration {
    let raw = preintegrate_raw(gyro, accel, t_start_ns, t_end_ns);
    ImuPreintegration {
        dt_s: raw.dt_s,
        delta_r: raw.delta_r,
        delta_v: raw.delta_v,
        delta_p: raw.delta_p,
        samples_used: raw.samples_used,
    }
}

/// Estimate the **specific force at rest** (the accelerometer's gravity reading) in frame-0
/// body axes over `[t_start_ns, t_end_ns]`.
///
/// The estimator is the time-weighted mean `(1/T) * integral R_0k * (f_k - b_a) dt` computed
/// with the same preintegrated on-manifold rotation as the navigation state. For a burst held
/// near rest this equals `-g_W` rotated into frame 0 (magnitude ~`9.81 m/s^2`, pointing
/// opposite physical gravity); hand impulse averages to zero over the burst. Returns `None`
/// when the window contains no usable IMU interval or when no accelerometer samples exist to
/// average (a gyro-only window measures no specific force).
pub fn estimate_gravity_body0(
    gyro: &[ImuGyroSample],
    accel: &[ImuAccelSample],
    t_start_ns: i64,
    t_end_ns: i64,
) -> Option<[f64; 3]> {
    // The estimate is a time-weighted mean of accelerometer specific force. With no
    // accelerometer samples `sample_accel_nearest` falls back to zero, and reporting that
    // fallback as `Some([0, 0, 0])` would claim a physically impossible rest reading and
    // silently disable gravity compensation in `preintegrate_imu_manifold_with_gravity`.
    // `ABRAS_SABOTAGE_BURST_GRAVITY_NO_ACCEL=1|true` restores that old behaviour (test only).
    if accel.is_empty() && !burst_gravity_no_accel_sabotage() {
        return None;
    }
    let raw = preintegrate_raw(gyro, accel, t_start_ns, t_end_ns);
    if raw.dt_s > 1e-9 && raw.samples_used > 0 {
        Some(raw.mean_specific_force)
    } else {
        None
    }
}

/// Forster preintegration with the constant gravity specific force `gravity_body0` removed
/// from every accelerometer sample, yielding the kinematic velocity/translation in frame 0.
///
/// Sign convention: `gravity_body0` is the **rest reading** returned by
/// [`estimate_gravity_body0`] (specific force, pointing up, `|g| ~ 9.81 m/s^2`). The physical
/// gravity vector is `-gravity_body0`; the kinematic acceleration is
/// `R_0k * f_k - gravity_body0`, which is what this function integrates. Because the estimate
/// is constant in frame-0 axes, subtracting it sample-by-sample is exactly equivalent to the
/// analytic correction `delta_p -= 0.5 * gravity_body0 * T^2`, `delta_v -= gravity_body0 * T`.
pub fn preintegrate_imu_manifold_with_gravity(
    gyro: &[ImuGyroSample],
    accel: &[ImuAccelSample],
    t_start_ns: i64,
    t_end_ns: i64,
    gravity_body0: [f64; 3],
) -> ImuPreintegration {
    let mut raw = preintegrate_raw(gyro, accel, t_start_ns, t_end_ns);
    // `ABRAS_SABOTAGE_BURST_GRAVITY=1|true` skips the correction and returns the raw
    // specific-force integral (the phantom `0.5*g*T^2` translation); test-only red leg.
    if !burst_gravity_sabotage() {
        let t = raw.dt_s;
        for c in 0..3 {
            raw.delta_p[c] -= 0.5 * gravity_body0[c] * t * t;
            raw.delta_v[c] -= gravity_body0[c] * t;
        }
    }
    ImuPreintegration {
        dt_s: raw.dt_s,
        delta_r: raw.delta_r,
        delta_v: raw.delta_v,
        delta_p: raw.delta_p,
        samples_used: raw.samples_used,
    }
}

fn sample_accel_nearest(accel: &[ImuAccelSample], t_ns: i64) -> [f64; 3] {
    if accel.is_empty() {
        return [0.0, 0.0, 0.0];
    }
    let idx = accel.partition_point(|s| s.t_ns < t_ns);
    let best = if idx == 0 {
        &accel[0]
    } else if idx >= accel.len() {
        &accel[accel.len() - 1]
    } else if (accel[idx].t_ns - t_ns).abs() < (t_ns - accel[idx - 1].t_ns).abs() {
        &accel[idx]
    } else {
        &accel[idx - 1]
    };
    if burst_imu_bias_sabotage() {
        // Test-only leg: the pre-calibration body sample.
        return [best.ax, best.ay, best.az];
    }
    [best.ax - best.bx, best.ay - best.by, best.az - best.bz]
}

// ============================================================================
// 2. OIS Hall-Sensor Continuous Rolling-Shutter Principal-Point Trajectory
// ============================================================================

/// Evaluate the exact OIS Hall-sensor optical principal-point shift `(dx_px, dy_px)` at
/// scanline `row_y` of frame height `height`, synced to `frame_t0_ns + (row_y / height) * skew_ns`.
pub fn interpolate_ois_at_scanline(
    samples: &[OisSample],
    frame_t0_ns: i64,
    rolling_shutter_skew_ns: i64,
    row_y: f64,
    height: f64,
) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let frac = (row_y / height.max(1.0)).clamp(0.0, 1.0);
    let t = (frame_t0_ns as f64) + frac * (rolling_shutter_skew_ns as f64);
    if t <= samples[0].t_ns as f64 {
        return (samples[0].dx_px, samples[0].dy_px);
    }
    let last = samples.len() - 1;
    if t >= samples[last].t_ns as f64 {
        return (samples[last].dx_px, samples[last].dy_px);
    }
    let idx = samples
        .partition_point(|s| (s.t_ns as f64) < t)
        .clamp(1, last);
    let a = samples[idx - 1];
    let b = samples[idx];
    let span = ((b.t_ns - a.t_ns) as f64).max(1.0);
    let u = ((t - (a.t_ns as f64)) / span).clamp(0.0, 1.0);
    (
        a.dx_px + u * (b.dx_px - a.dx_px),
        a.dy_px + u * (b.dy_px - a.dy_px),
    )
}

// ============================================================================
// 3. Wronski (SIGGRAPH 2019) + OISSR (ACM MM 2022) Zero-Demosaicing
//    Multi-Frame Super-Resolution From Unmerged GBRG RAW10 Bursts
// ============================================================================

// Test-only sabotage legs for the burst path. Only the exact strings `1` and
// `true` enable a leg; `0`, empty, `false`, or any other value disables it, so
// a gate or profiling matrix that exports every sabotage flag as `0` cannot
// perturb the live scan path. Each leg is read once per process in test builds;
// the shipped library compiles it to a constant `false` and never calls
// `getenv`.

/// Pure predicate shared by this file's sabotage legs.
#[cfg(test)]
#[inline]
fn sabotage_flag_enabled(value: Option<&str>) -> bool {
    matches!(value, Some("1") | Some("true"))
}

/// `ABRAS_SABOTAGE_WRONSKI_INPLACE=1|true`: return the unnormalized Wronski
/// accumulator, the exact defect an in-place refactor can introduce. Red leg
/// for `wronski_fuse_returns_normalized_weighted_mean`.
#[cfg(test)]
#[inline]
fn wronski_inplace_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_WRONSKI_INPLACE")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the diagnostic switch is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn wronski_inplace_sabotage() -> bool {
    false
}

/// Return the pre-fix `so3_log` body only when `ABRAS_SABOTAGE_SO3_LOG_NEAR_PI=1|true`
/// is set in a test build; `None` in every shipped build and in unset test runs. Red
/// leg for `so3_log_is_accurate_at_and_around_pi` (the old body divides a
/// rounding-noise skew vector by `sin(theta)` near `theta = pi`).
#[inline]
fn so3_log_legacy_override(r: &Mat3) -> Option<[f64; 3]> {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_SO3_LOG_NEAR_PI")
                    .ok()
                    .as_deref(),
            )
        });
        if enabled {
            return Some(so3_log_legacy_acos(r));
        }
    }
    let _ = r;
    None
}

/// `ABRAS_SABOTAGE_SO3_LOG_IDENTITY=1|true`: bypass the exact-identity shortcut in
/// `so3_log`, so `so3_log(I)` falls through to `0 / 0` and returns NaN. Red leg for
/// `so3_log_of_exact_identity_returns_exact_zero`. Unit-test only.
#[inline]
fn so3_log_identity_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_SO3_LOG_IDENTITY")
                    .ok()
                    .as_deref(),
            )
        }) {
            return true;
        }
    }
    false
}

/// `ABRAS_SABOTAGE_BURST_FLAT=1|true`: disable the flat/low-contrast texture
/// gate, so a textureless patch reports an arbitrary finite depth. Red leg for
/// `flat_burst_is_masked_to_nan_depths`.
#[cfg(test)]
#[inline]
fn burst_flat_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(std::env::var("ABRAS_SABOTAGE_BURST_FLAT").ok().as_deref())
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn burst_flat_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_BURST_IDENTITY=1|true`: force the identity-pose (unwarped) path
/// even when per-frame rotations are supplied, so a pure-rotation burst is sampled
/// without the `R_0k^T` warp. Red leg for
/// `pure_rotation_burst_reproduces_the_reference_frame_at_identity_pose`.
/// Unit-test only: the env read and the name string are compiled out of shipped builds.
#[inline]
fn burst_identity_sabotage() -> bool {
    #[cfg(test)]
    {
        static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *FLAG.get_or_init(|| {
            sabotage_flag_enabled(
                std::env::var("ABRAS_SABOTAGE_BURST_IDENTITY")
                    .ok()
                    .as_deref(),
            )
        }) {
            return true;
        }
    }
    false
}

/// `ABRAS_SABOTAGE_BURST_REFERENCE=1|true`: include the reference frame in the
/// photometric-consistency cost again, so a blurred reference biases the depth
/// sweep. Red leg for `reference_frame_blur_does_not_bias_the_micro_depth_sweep`.
#[cfg(test)]
#[inline]
fn burst_reference_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_BURST_REFERENCE")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn burst_reference_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_BURST_SUPPORT=1|true`: disable the sample-support mask, so
/// border pixels silently clamp and report an extrapolated depth. Red leg for
/// `unsupported_border_pixels_are_marked_invalid_not_extrapolated`.
#[cfg(test)]
#[inline]
fn burst_support_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_BURST_SUPPORT")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn burst_support_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_BURST_STALE_CONSENSUS=1|true`: count every `burst_luma` frame in
/// the trimmed consensus even when `baselines_m` is shorter, so `vals` slots the
/// sweep never wrote (stale zeros) vote on the cost. Red leg for
/// `frames_without_baselines_do_not_vote_through_stale_consensus_slots`.
#[cfg(test)]
#[inline]
fn burst_stale_consensus_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_BURST_STALE_CONSENSUS")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn burst_stale_consensus_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_BURST_IMU_BIAS=1|true`: integrate the uncalibrated gyro and accel
/// samples without subtracting their estimated drift biases, restoring the
/// pre-calibration defect. Red leg for
/// `forster_so3_imu_preintegration_integrates_exact_rotation`, whose fixture carries a
/// 0.03 rad/s z bias that the correction must remove (it integrates 0.515 rad instead of
/// the exact 0.5 rad).
#[cfg(test)]
#[inline]
fn burst_imu_bias_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_BURST_IMU_BIAS")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn burst_imu_bias_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_BURST_GRAVITY=1|true`: skip the constant-gravity subtraction in
/// [`preintegrate_imu_manifold_with_gravity`], returning the raw specific-force integral
/// (the phantom `0.5*g*T^2` translation). Red leg for
/// `gravity_compensation_recovers_a_small_translation_with_gravity_on_x`,
/// `..._on_y`, and `resting_burst_with_gravity_on_x_has_no_baseline_after_compensation`.
#[cfg(test)]
#[inline]
fn burst_gravity_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_BURST_GRAVITY")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn burst_gravity_sabotage() -> bool {
    false
}

/// `ABRAS_SABOTAGE_BURST_GRAVITY_NO_ACCEL=1|true`: with no accelerometer samples, report
/// the zero fallback from [`sample_accel_nearest`] as a measured rest reading
/// (`Some([0, 0, 0])`) instead of `None`. Red leg for
/// `gravity_estimate_is_unavailable_without_accelerometer_samples`.
#[cfg(test)]
#[inline]
fn burst_gravity_no_accel_sabotage() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| {
        sabotage_flag_enabled(
            std::env::var("ABRAS_SABOTAGE_BURST_GRAVITY_NO_ACCEL")
                .ok()
                .as_deref(),
        )
    })
}

/// Production twin: the leg is compiled out of shipped builds.
#[cfg(not(test))]
#[inline]
fn burst_gravity_no_accel_sabotage() -> bool {
    false
}

/// Fuse `K` unmerged Bayer CFA frames (`frames[k]` of size `width × height`) with known
/// sub-pixel optical shifts `shifts_px[k] = (dx_k, dy_k)` (initialized directly from OIS
/// Hall-sensor + `SO(3)` IMU preintegration!) into a **100% demosaic-free, alias-free
/// linear RGB master image** via Wronski et al. (SIGGRAPH 2019) anisotropic Gaussian kernel
/// regression.
///
/// Every physical R, G, and B photodiode from all `K` burst frames splats directly onto the
/// target grid with an edge-aware anisotropic covariance kernel `exp(-0.5 * d^T Sigma^{-1} d)`,
/// eliminating single-frame Bayer interpolation zipper artifacts while boosting SNR by up to
/// `+10 * log10(K)` dB (`+7.78 dB` for a 6-frame burst). A frame shorter than
/// `width * height` is skipped rather than fused.
pub fn wronski_oissr_zero_demosaic_fuse(
    frames: &[&[f64]],
    shifts_px: &[(f64, f64)],
    width: usize,
    height: usize,
    pattern: CfaPattern,
    kernel_sigma: f64,
) -> Vec<[f64; 3]> {
    let n_px = width * height;
    let mut num = vec![[0.0_f64; 3]; n_px];
    let mut den = vec![[0.0_f64; 3]; n_px];
    if frames.is_empty() {
        return num;
    }

    // Estimate local structure tensor on frame 0 luminance for anisotropic kernel steering
    let inv_s2 = 1.0 / (2.0 * kernel_sigma.max(0.35).powi(2));
    let radius = 2isize;

    for (&frame, &(dx, dy)) in frames.iter().zip(shifts_px) {
        if frame.len() < n_px {
            continue;
        }
        for sy in 0..height {
            for sx in 0..width {
                let val = frame[sy * width + sx];
                let ch = pattern.color_at(sx, sy);
                // Map frame-k sample into reference frame-0 coordinates
                let rx = (sx as f64) - dx;
                let ry = (sy as f64) - dy;
                let cx = rx.round() as isize;
                let cy = ry.round() as isize;

                // Local gradient anisotropy from same-color neighbors (2px stride)
                let gx = if sx >= 2 && sx + 2 < width {
                    frame[sy * width + sx + 2] - frame[sy * width + sx - 2]
                } else {
                    0.0
                };
                let gy = if sy >= 2 && sy + 2 < height {
                    frame[(sy + 2) * width + sx] - frame[(sy - 2) * width + sx]
                } else {
                    0.0
                };
                let gnorm = (gx * gx + gy * gy).sqrt();
                let (ux, uy, aniso) = if gnorm > 1e-4 {
                    // Stretch kernel along edge tangent (-gy, gx), tighten across gradient (gx, gy)
                    (-gy / gnorm, gx / gnorm, (1.0 + 3.0 * gnorm).min(2.8))
                } else {
                    (1.0, 0.0, 1.0)
                };

                for oy in -radius..=radius {
                    let ty = cy + oy;
                    if ty < 0 || ty >= height as isize {
                        continue;
                    }
                    for ox in -radius..=radius {
                        let tx = cx + ox;
                        if tx < 0 || tx >= width as isize {
                            continue;
                        }
                        let ex = (tx as f64) - rx;
                        let ey = (ty as f64) - ry;
                        let par = ex * ux + ey * uy;
                        let perp = -ex * uy + ey * ux;
                        let d2 = (par / aniso).powi(2) + (perp * aniso).powi(2);
                        let w = (-d2 * inv_s2).exp();
                        let tidx = (ty as usize) * width + (tx as usize);
                        num[tidx][ch] += w * val;
                        den[tidx][ch] += w;
                    }
                }
            }
        }
    }

    // Normalize the weighted sums in place: `num` becomes the output, so the function holds two
    // full RGB accumulators (`num` + `den`) instead of three (`num` + `den` + a fresh `out`).
    // At 50 MP that removes a 1.2 GB allocation. The arithmetic is unchanged.
    //
    // `ABRAS_SABOTAGE_WRONSKI_INPLACE=1|true` returns the unnormalized accumulator, the
    // exact defect an in-place refactor can introduce, so
    // `wronski_fuse_returns_normalized_weighted_mean` can be shown red. Test-only,
    // cached once per process; `0` or any other value disables it.
    if wronski_inplace_sabotage() {
        return num;
    }
    for i in 0..n_px {
        for c in 0..3 {
            num[i][c] = if den[i][c] > 1e-12 {
                num[i][c] / den[i][c]
            } else {
                0.0
            };
        }
    }
    num
}

// ============================================================================
// 4. DoCam (MobiCom 2022) / Shakes on a Plane (CVPR 2023) Micro-Baseline Depth
//    + Chugunov (CVPR 2024) Specular Skin-Glare Spline Layer Separation
// ============================================================================

/// Result of the Chugunov (CVPR 2024)-motivated diffuse/specular burst decomposition: the
/// diffuse layer is the lower-quantile trimmed consensus of the aligned burst, and the
/// specular layer is the reference frame's positive residual above it.
#[derive(Debug, Clone)]
pub struct BurstLayerSeparation {
    /// Glare-free diffuse ear-cartilage albedo (`width × height`).
    pub diffuse: Vec<f64>,
    /// Isolated sliding specular skin-glare layer (`width × height`).
    pub specular: Vec<f64>,
    /// Micro-baseline metric depth map in meters (`DoCam` / `Shakes on a Plane`).
    pub depth_m: Vec<f64>,
}

/// Separate a rigid diffuse 3D surface from a sliding specular skin-glare highlight across a
/// `K`-frame handheld tremor burst (Chugunov et al., CVPR 2024) while recovering micro-baseline
/// metric depth `Z(x, y) = f_px * baseline_m / disparity_px` (DoCam / Shakes on a Plane).
///
/// Physics exploited:
/// - True diffuse ear cartilage translates at parallax velocity `v_diff(Z) = f_px * B / Z`.
/// - Specular glare on curved oily skin translates at `v_spec != v_diff` (roughly `2×` surface-normal
///   reflection angle shift), creating positive brightness outliers relative to the aligned rigid
///   diffuse consensus across the `K` frames.
/// - Taking the lower-quantile trimmed consensus across the `K` aligned burst frames isolates
///   the true diffuse albedo (`diffuse`) and captures the excess moving highlight energy in
///   `specular`.
#[allow(clippy::too_many_arguments)]
pub fn separate_specular_and_micro_depth(
    burst_luma: &[&[f64]],
    baselines_m: &[(f64, f64)], // (bx_m, by_m) physical tremor + OIS camera translation per frame
    width: usize,
    height: usize,
    focal_px: f64,
    z_min_m: f64,
    z_max_m: f64,
    n_depth_planes: usize,
) -> BurstLayerSeparation {
    separate_specular_and_micro_depth_with_rot(
        burst_luma,
        baselines_m,
        &[],
        0.5 * (width as f64 - 1.0),
        0.5 * (height as f64 - 1.0),
        width,
        height,
        focal_px,
        z_min_m,
        z_max_m,
        n_depth_planes,
    )
}

/// Rotation-aware variant of [`separate_specular_and_micro_depth`].
///
/// `rotations[k]` is frame `k`'s `R_0k` (from [`ImuPreintegration::delta_r`]); each sample is
/// mapped through `K * R_0k^T * K^-1` with principal point `(cx_px, cy_px)` before the
/// translational baseline shift. This is required whenever the burst rotates: a 1 deg yaw at
/// `f = 400 px` moves the image by ~7 px, which the translation-only sweep would otherwise
/// misinterpret as centimetres of parallax. An empty `rotations` slice reproduces the
/// translation-only behaviour exactly.
///
/// `baselines_m` must hold one `(bx_m, by_m)` per frame in `burst_luma`, and `rotations` must
/// be empty or hold one entry per frame. Every `burst_luma` frame must hold at least
/// `width * height` samples; the sweep indexes them directly, so the scan front end validates
/// this before calling. `z_min_m <= z_max_m` must both be finite (the sweep's final depth
/// clamp panics on an inverted or NaN window). The inverse-depth sweep itself clamps both
/// window ends to `>= 0.05 m` (`1 / z.max(0.05)`), so a `z_min_m` closer than 5 cm is searched
/// from 5 cm outward even though the returned depth is clamped to the caller's window.
#[allow(clippy::too_many_arguments)]
pub fn separate_specular_and_micro_depth_with_rot(
    burst_luma: &[&[f64]],
    baselines_m: &[(f64, f64)],
    rotations: &[Mat3],
    cx_px: f64,
    cy_px: f64,
    width: usize,
    height: usize,
    focal_px: f64,
    z_min_m: f64,
    z_max_m: f64,
    n_depth_planes: usize,
) -> BurstLayerSeparation {
    let n_px = width * height;
    let mut diffuse = vec![0.0_f64; n_px];
    let mut specular = vec![0.0_f64; n_px];
    let mut depth_m = vec![0.5 * (z_min_m + z_max_m); n_px];
    if burst_luma.is_empty() || width == 0 || height == 0 {
        return BurstLayerSeparation {
            diffuse,
            specular,
            depth_m,
        };
    }
    micro_depth_rect(
        burst_luma,
        baselines_m,
        rotations,
        cx_px,
        cy_px,
        width,
        height,
        0,
        width,
        0,
        height,
        focal_px,
        z_min_m,
        z_max_m,
        n_depth_planes,
        &mut depth_m,
        &mut diffuse,
        &mut specular,
    );
    BurstLayerSeparation {
        diffuse,
        specular,
        depth_m,
    }
}

/// Tiled variant of [`separate_specular_and_micro_depth`] for frames above the
/// single-pass pixel guard.
///
/// Every output pixel's plane sweep is independent and samples the **full** frame
/// with image-edge clamping, so the tiling is a pure work partition: the returned
/// layers are bit-identical to the single-pass function. `tile_px` bounds each
/// rectangle (clamped to at least one pixel).
#[allow(clippy::too_many_arguments)]
pub fn separate_specular_and_micro_depth_tiled(
    burst_luma: &[&[f64]],
    baselines_m: &[(f64, f64)],
    width: usize,
    height: usize,
    focal_px: f64,
    z_min_m: f64,
    z_max_m: f64,
    n_depth_planes: usize,
    tile_px: usize,
) -> BurstLayerSeparation {
    separate_specular_and_micro_depth_tiled_with_rot(
        burst_luma,
        baselines_m,
        &[],
        0.5 * (width as f64 - 1.0),
        0.5 * (height as f64 - 1.0),
        width,
        height,
        focal_px,
        z_min_m,
        z_max_m,
        n_depth_planes,
        tile_px,
    )
}

/// Rotation-aware variant of [`separate_specular_and_micro_depth_tiled`]; per-pixel output is
/// bit-identical to [`separate_specular_and_micro_depth_with_rot`].
#[allow(clippy::too_many_arguments)]
pub fn separate_specular_and_micro_depth_tiled_with_rot(
    burst_luma: &[&[f64]],
    baselines_m: &[(f64, f64)],
    rotations: &[Mat3],
    cx_px: f64,
    cy_px: f64,
    width: usize,
    height: usize,
    focal_px: f64,
    z_min_m: f64,
    z_max_m: f64,
    n_depth_planes: usize,
    tile_px: usize,
) -> BurstLayerSeparation {
    let n_px = width * height;
    let mut diffuse = vec![0.0_f64; n_px];
    let mut specular = vec![0.0_f64; n_px];
    let mut depth_m = vec![0.5 * (z_min_m + z_max_m); n_px];
    if burst_luma.is_empty() || width == 0 || height == 0 {
        return BurstLayerSeparation {
            diffuse,
            specular,
            depth_m,
        };
    }

    let tile = tile_px.max(1);
    for y0 in (0..height).step_by(tile) {
        let y1 = (y0 + tile).min(height);
        for x0 in (0..width).step_by(tile) {
            let x1 = (x0 + tile).min(width);
            micro_depth_rect(
                burst_luma,
                baselines_m,
                rotations,
                cx_px,
                cy_px,
                width,
                height,
                x0,
                x1,
                y0,
                y1,
                focal_px,
                z_min_m,
                z_max_m,
                n_depth_planes,
                &mut depth_m,
                &mut diffuse,
                &mut specular,
            );
        }
    }

    BurstLayerSeparation {
        diffuse,
        specular,
        depth_m,
    }
}

/// Flat / low-contrast burst gate threshold: minimum peak-to-peak luma range of a pixel's
/// 3x3 neighborhood across the disparity-bearing frames for that pixel to count as textured.
/// Frames are normalized luma in `[0, 1]`, so `0.008` is ~2/255 (two 8-bit luma counts).
///
/// Calibration (measured by the fixtures in `mod tests`, 400 px focal length, 0.20-0.30 m
/// window): a constant patch measures 0.0; a flat patch with deterministic +-0.0015 luma
/// noise peaks at 0.0030 (2.7x below the threshold); a pinna-like patch with 0.15 texture
/// contrast measures at least 0.072 (9x above); a Gaussian sigma-2 px defocused
/// high-frequency patch measures below 1e-6 (>8000x below).
const FLAT_PATCH_CONTRAST_MIN: f64 = 0.008;

/// Plane-sweep core over one output rectangle `[x0, x1) x [y0, y1)`.
///
/// `rotations[k]` is frame `k`'s preintegrated `R_0k` (maps frame-k vectors into frame 0;
/// `rotations[0]` should be identity). When present, every sample coordinate `(px, py)` —
/// patch center and the 3×3 patch offsets alike — is first mapped through the rotation
/// homography `H = K * R_0k^T * K^-1` with `K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]`, and the
/// translation shift `-f * (bx, by) / z` is applied in frame-k pixels afterwards. An empty
/// slice disables the warp (exact pre-rotation behaviour). `cx_px`/`cy_px` are the principal
/// point of the shared intrinsic matrix.
///
/// Frame 0 is the reference: the output layers live in its coordinates and
/// `specular = frame0 - diffuse`. It is normally a zero-baseline frame (or an OISSR-fused
/// composite on the RAW path), so it contributes no disparity; with three or more frames it
/// is excluded from the photometric-consistency cost and only the disparity-bearing frames
/// `1..n` vote on depth.
#[allow(clippy::too_many_arguments)]
fn micro_depth_rect(
    burst_luma: &[&[f64]],
    baselines_m: &[(f64, f64)],
    rotations: &[Mat3],
    cx_px: f64,
    cy_px: f64,
    width: usize,
    height: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    focal_px: f64,
    z_min_m: f64,
    z_max_m: f64,
    n_depth_planes: usize,
    depth_m: &mut [f64],
    diffuse: &mut [f64],
    specular: &mut [f64],
) {
    // `ABRAS_SABOTAGE_BURST_FLAT=1|true` disables the flat/low-contrast texture gate
    // (old behaviour: a textureless patch reports an arbitrary finite depth).
    // Test-only and cached once per process; `0` or any other value keeps the gate.
    let flat_gate = !burst_flat_sabotage();
    micro_depth_rect_with_flat_gate(
        burst_luma,
        baselines_m,
        rotations,
        cx_px,
        cy_px,
        width,
        height,
        x0,
        x1,
        y0,
        y1,
        focal_px,
        z_min_m,
        z_max_m,
        n_depth_planes,
        depth_m,
        diffuse,
        specular,
        flat_gate,
    );
}

/// Body of [`micro_depth_rect`] with the flat gate made explicit, so the sabotage test can
/// exercise the pre-gate path without racing on the process environment.
#[allow(clippy::too_many_arguments)]
fn micro_depth_rect_with_flat_gate(
    burst_luma: &[&[f64]],
    baselines_m: &[(f64, f64)],
    rotations: &[Mat3],
    cx_px: f64,
    cy_px: f64,
    width: usize,
    height: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    focal_px: f64,
    z_min_m: f64,
    z_max_m: f64,
    n_depth_planes: usize,
    depth_m: &mut [f64],
    diffuse: &mut [f64],
    specular: &mut [f64],
    flat_gate: bool,
) {
    let k_frames = burst_luma.len();
    let sample_bilin = |img: &[f64], fx: f64, fy: f64| -> f64 {
        let cx = fx.clamp(0.0, (width - 1) as f64);
        let cy = fy.clamp(0.0, (height - 1) as f64);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(width - 1);
        let y1 = (y0 + 1).min(height - 1);
        let tx = cx - (x0 as f64);
        let ty = cy - (y0 as f64);
        let a = img[y0 * width + x0] + tx * (img[y0 * width + x1] - img[y0 * width + x0]);
        let b = img[y1 * width + x0] + tx * (img[y1 * width + x1] - img[y1 * width + x0]);
        a + ty * (b - a)
    };

    let n_planes = n_depth_planes.max(8);
    let inv_z_min = 1.0 / z_max_m.max(0.05);
    let inv_z_max = 1.0 / z_min_m.max(0.05);
    let inv_step = (inv_z_max - inv_z_min) / ((n_planes - 1) as f64);
    // Frame-k rotation transposes: H maps a frame-0 ray d0 to R_0k^T d0 in frame k.
    let rot_t: Vec<Mat3> = rotations.iter().map(mat3_transpose).collect();
    let warped = !rot_t.is_empty() && !burst_identity_sabotage();

    // The reference frame (index 0) has a zero baseline: its sampling position does not depend
    // on the candidate depth, so it carries no disparity and cannot constrain the sweep. On the
    // RAW path it is also an OISSR-fused composite whose residual translation blur is not
    // modelled by the baselines. It therefore anchors the output (frame-0 coordinates, the
    // diffuse/specular split) but is excluded from the photometric-consistency cost whenever
    // at least two disparity-bearing frames remain. A blurred reference then cannot bias the
    // recovered depth (the cost is independent of its pixels). Two-frame bursts keep both
    // frames: excluding one would leave a single sample and a flat cost.
    // `ABRAS_SABOTAGE_BURST_REFERENCE=1|true` restores the old reference-in-cost
    // behaviour. Test-only and cached once per process; `0` or any other value keeps
    // the reference excluded.
    let cons_start = if k_frames >= 3 && !burst_reference_sabotage() {
        1usize
    } else {
        0usize
    };
    // The sweep's `zip` stops at the shorter of `burst_luma` and `baselines_m`, so only
    // `min(k_frames, baselines_m.len()) - cons_start` `vals` slots are written per patch.
    // The trimmed consensus must count exactly those; counting every luma frame would sort
    // stale zeros from the previous patch into the cost. `ABRAS_SABOTAGE_BURST_STALE_CONSENSUS=1|true`
    // restores the stale-slot count. Test-only and cached once per process.
    let n_cons = if burst_stale_consensus_sabotage() {
        k_frames - cons_start
    } else {
        k_frames.min(baselines_m.len()).saturating_sub(cons_start)
    };
    // Lower 60% consensus is invariant to bright positive specular glare spikes!
    let keep = ((n_cons * 3) / 5).max(2).min(n_cons);
    // `ABRAS_SABOTAGE_BURST_SUPPORT=1|true` disables the sample-support mask (old
    // behaviour: border pixels silently clamp and report an extrapolated depth).
    // Test-only and cached once per process; `0` or any other value keeps the mask.
    let validity_mask = !burst_support_sabotage();

    // Degenerate burst guard: with fewer than two frames contributing to the consensus cost
    // the trimmed variance is identically zero at every plane, so the sweep minimum is an
    // arbitrary tie. Depth is unmeasurable and the gate marks every pixel invalid.
    // `n_cons` is exactly the number of sampled consensus frames per patch.

    // Flat / blurred gate: largest peak-to-peak range of the 3x3 patch across the
    // disparity-bearing frames (consensus frames), sampled at the rotation-warped positions.
    // Rotation is depth-independent and the translational baseline only shifts a patch, so
    // the range is a stable local-contrast estimate. A patch below `FLAT_PATCH_CONTRAST_MIN`
    // carries no photometric signal that can discriminate the sweep planes; the sweep
    // minimum there is an arbitrary tie, so its depth is marked NaN like unsupported pixels.
    let patch_texture = |x: usize, y: usize| -> f64 {
        let mut texture = 0.0_f64;
        for (k, &img) in burst_luma
            .iter()
            .take(baselines_m.len())
            .enumerate()
            .skip(cons_start)
        {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for oy in -1isize..=1 {
                let py = ((y as isize) + oy).clamp(0, (height as isize) - 1) as f64;
                for ox in -1isize..=1 {
                    let px = ((x as isize) + ox).clamp(0, (width as isize) - 1) as f64;
                    let (sx, sy) = if warped {
                        let rt = &rot_t[k];
                        let d0x = (px - cx_px) / focal_px;
                        let d0y = (py - cy_px) / focal_px;
                        let xk = rt[0][0] * d0x + rt[0][1] * d0y + rt[0][2];
                        let yk = rt[1][0] * d0x + rt[1][1] * d0y + rt[1][2];
                        let zk = rt[2][0] * d0x + rt[2][1] * d0y + rt[2][2];
                        if zk.abs() < 1e-9 {
                            (px, py)
                        } else {
                            (cx_px + focal_px * xk / zk, cy_px + focal_px * yk / zk)
                        }
                    } else {
                        (px, py)
                    };
                    let v = sample_bilin(img, sx, sy);
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            texture = texture.max(hi - lo);
        }
        texture
    };

    // Sweep inverse-depth planes (plane-sweep stereo along the exact tremor + OIS baseline!)
    let mut vals = vec![0.0_f64; k_frames];
    let mut costs = vec![0.0_f64; n_planes];
    for y in y0..y1 {
        for x in x0..x1 {
            let mut best_cost = f64::INFINITY;
            let mut best_p = 0usize;
            let mut best_diff = burst_luma[0][y * width + x];

            for (p, cost_slot) in costs.iter_mut().enumerate() {
                let frac = (p as f64) / ((n_planes - 1) as f64);
                let inv_z = inv_z_min + frac * (inv_z_max - inv_z_min);

                // Evaluate 3x3 patch robust cost (lower-half trimmed variance rejects specular glare!)
                let mut patch_cost = 0.0_f64;
                let mut center_min2 = 0.0_f64;
                for oy in -1isize..=1 {
                    let py = ((y as isize) + oy).clamp(0, (height as isize) - 1) as f64;
                    for ox in -1isize..=1 {
                        let px = ((x as isize) + ox).clamp(0, (width as isize) - 1) as f64;
                        for (k, (&img, &(bx, by))) in burst_luma
                            .iter()
                            .zip(baselines_m)
                            .enumerate()
                            .skip(cons_start)
                        {
                            let (wx, wy) = if warped {
                                let rt = &rot_t[k];
                                let d0x = (px - cx_px) / focal_px;
                                let d0y = (py - cy_px) / focal_px;
                                let xk = rt[0][0] * d0x + rt[0][1] * d0y + rt[0][2];
                                let yk = rt[1][0] * d0x + rt[1][1] * d0y + rt[1][2];
                                let zk = rt[2][0] * d0x + rt[2][1] * d0y + rt[2][2];
                                if zk.abs() < 1e-9 {
                                    (px, py)
                                } else {
                                    (cx_px + focal_px * xk / zk, cy_px + focal_px * yk / zk)
                                }
                            } else {
                                (px, py)
                            };
                            let sx = wx - focal_px * bx * inv_z;
                            let sy = wy - focal_px * by * inv_z;
                            vals[k - cons_start] = sample_bilin(img, sx, sy);
                        }
                        vals[..n_cons].sort_by(|a, b| a.total_cmp(b));
                        let mean = vals[..keep].iter().sum::<f64>() / (keep as f64);
                        let var = vals[..keep]
                            .iter()
                            .map(|&v| (v - mean) * (v - mean))
                            .sum::<f64>()
                            / (keep as f64);
                        patch_cost += var;
                        if ox == 0 && oy == 0 {
                            center_min2 = mean;
                        }
                    }
                }
                *cost_slot = patch_cost;
                if patch_cost < best_cost {
                    best_cost = patch_cost;
                    best_p = p;
                    best_diff = center_min2;
                }
            }

            // Parabolic sub-plane refinement of the cost minimum in inverse depth. The cost
            // near the true inverse depth is locally quadratic, so the vertex of the parabola
            // through (p-1, p, p+1) recovers the depth to well below the plane spacing.
            let mut refined_inv = inv_z_min + (best_p as f64) * inv_step;
            if best_p > 0 && best_p + 1 < n_planes {
                let c_m = costs[best_p - 1];
                let c_0 = costs[best_p];
                let c_p = costs[best_p + 1];
                let denom = c_m - 2.0 * c_0 + c_p;
                if denom > 1e-15 {
                    let delta = (0.5 * (c_m - c_p) / denom).clamp(-0.5, 0.5);
                    refined_inv += delta * inv_step;
                }
            }
            let best_z = if refined_inv > 1e-9 {
                (1.0 / refined_inv).clamp(z_min_m, z_max_m)
            } else {
                0.5 * (z_min_m + z_max_m)
            };

            // A depth is only measured where every disparity-bearing frame can actually
            // sample the patch across the whole sweep window: the lateral baseline moves each
            // sample by `f*(bx,by)/z`, and a sample that leaves the image is clamped to the
            // border by `sample_bilin`, silently comparing edge pixels instead of the patch.
            // The shift is largest at the near edge of the window (`inv_z_max = 1/z_min`), so
            // checking there covers every plane: if the near plane is supported, so is every
            // farther one. Checking only the chosen depth would let a border pixel whose true
            // depth is unsupported escape to a supported-but-wrong depth. Invalid pixels are
            // marked NaN so consumers skip them rather than fuse extrapolated depths.
            let inv_worst = inv_z_max;
            let mut supported = true;
            if validity_mask {
                'support: for (k, &(bx, by)) in baselines_m.iter().enumerate().skip(cons_start) {
                    for oy in [-1.0_f64, 1.0] {
                        for ox in [-1.0_f64, 1.0] {
                            let px = ((x as f64) + ox).clamp(0.0, (width - 1) as f64);
                            let py = ((y as f64) + oy).clamp(0.0, (height - 1) as f64);
                            let (wx, wy) = if warped {
                                let rt = &rot_t[k];
                                let d0x = (px - cx_px) / focal_px;
                                let d0y = (py - cy_px) / focal_px;
                                let xk = rt[0][0] * d0x + rt[0][1] * d0y + rt[0][2];
                                let yk = rt[1][0] * d0x + rt[1][1] * d0y + rt[1][2];
                                let zk = rt[2][0] * d0x + rt[2][1] * d0y + rt[2][2];
                                if zk.abs() < 1e-9 {
                                    (px, py)
                                } else {
                                    (cx_px + focal_px * xk / zk, cy_px + focal_px * yk / zk)
                                }
                            } else {
                                (px, py)
                            };
                            let sx = wx - focal_px * bx * inv_worst;
                            let sy = wy - focal_px * by * inv_worst;
                            if !(sx >= 0.0
                                && sx <= (width - 1) as f64
                                && sy >= 0.0
                                && sy <= (height - 1) as f64)
                            {
                                supported = false;
                                break 'support;
                            }
                        }
                    }
                }
            }

            // Flat / blurred gate: a textureless patch has an arbitrary plane-sweep minimum,
            // so the chosen depth is not a measurement. Only `depth_m` takes the NaN
            // convention (diffuse/specular remain written), matching the support mask above.
            if flat_gate && supported {
                supported = n_cons >= 2 && patch_texture(x, y) >= FLAT_PATCH_CONTRAST_MIN;
            }

            let idx = y * width + x;
            depth_m[idx] = if supported { best_z } else { f64::NAN };
            diffuse[idx] = best_diff;
            specular[idx] = (burst_luma[0][idx] - best_diff).max(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ois_interpolation_tracks_the_rolling_shutter_trajectory() {
        let samples = [
            OisSample {
                t_ns: 0,
                dx_px: 0.0,
                dy_px: 0.0,
            },
            OisSample {
                t_ns: 10_000_000,
                dx_px: 10.0,
                dy_px: -4.0,
            },
        ];
        // Mid-row of a 10 ms frame lies halfway along the trajectory, not frozen at sample 0.
        let (dx, dy) = interpolate_ois_at_scanline(&samples, 0, 10_000_000, 50.0, 100.0);
        assert!(
            (dx - 5.0).abs() < 1e-12,
            "mid-row dx must interpolate, got {dx}"
        );
        assert!(
            (dy + 2.0).abs() < 1e-12,
            "mid-row dy must interpolate, got {dy}"
        );
        // Top and bottom rows land on the trajectory endpoints.
        assert_eq!(
            interpolate_ois_at_scanline(&samples, 0, 10_000_000, 0.0, 100.0),
            (0.0, 0.0)
        );
        assert_eq!(
            interpolate_ois_at_scanline(&samples, 0, 10_000_000, 100.0, 100.0),
            (10.0, -4.0)
        );
        // A frame starting after the last sample holds the last value; empty samples are zero.
        assert_eq!(
            interpolate_ois_at_scanline(&samples, 20_000_000, 10_000_000, 0.0, 100.0),
            (10.0, -4.0)
        );
        assert_eq!(
            interpolate_ois_at_scanline(&[], 0, 10_000_000, 50.0, 100.0),
            (0.0, 0.0)
        );
    }

    #[test]
    fn forster_so3_imu_preintegration_integrates_exact_rotation() {
        // Constant rotation around Z at 1.0 rad/s for 0.5 s => exact 0.5 rad yaw!
        let mut gyro = Vec::new();
        let mut accel = Vec::new();
        for k in 0..=250 {
            let t = k * 2_000_000i64; // 500 Hz
            gyro.push(ImuGyroSample {
                t_ns: t,
                wx: 0.01,
                wy: -0.02,
                wz: 1.0 + 0.03,
                bx: 0.01,
                by: -0.02,
                bz: 0.03,
            });
            accel.push(ImuAccelSample {
                t_ns: t,
                ax: 0.0,
                ay: 0.0,
                az: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            });
        }
        let pre = preintegrate_imu_manifold(&gyro, &accel, 0, 500_000_000);
        let phi = so3_log(&pre.delta_r);
        assert!(phi[0].abs() < 1e-12 && phi[1].abs() < 1e-12);
        assert!(
            (phi[2] - 0.5).abs() < 1e-12,
            "SO(3) preintegrated yaw must equal exact 0.5 rad, got {}",
            phi[2]
        );
    }

    /// The rotation logarithm must stay valid up to and past `theta = pi`. The pre-fix
    /// `acos`/`sin(theta)` body divided a rounding-noise skew vector by `sin(theta)` and
    /// returned garbage within ~1e-6 rad of `pi` (measured on the pre-fix formula:
    /// 1.4e-4 rad error at `pi - 1e-6`, 3e3 rad at `pi - 1e-9`), and `acos` itself
    /// loses the angle to trace noise as `1/sin(theta)`.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_SO3_LOG_NEAR_PI=1` restores that body and turns this
    /// test red.
    #[test]
    fn so3_log_is_accurate_at_and_around_pi() {
        let axis_in = [0.3_f64, -0.5, 0.8];
        let n =
            (axis_in[0] * axis_in[0] + axis_in[1] * axis_in[1] + axis_in[2] * axis_in[2]).sqrt();
        let axis = [axis_in[0] / n, axis_in[1] / n, axis_in[2] / n];
        let pi = std::f64::consts::PI;

        // Approach the branch cut from both sides: `Exp((pi - eps) a)` has log
        // `+(pi - eps) a`; `Exp((pi + eps) a)` is the same matrix as `Exp(-(pi - eps) a)`,
        // so its principal log is `-(pi - eps) a`.
        for &eps in &[1e-1_f64, 1e-3, 1e-6, 1e-9, 1e-12] {
            for &(theta, signed_angle) in &[(pi - eps, pi - eps), (pi + eps, -(pi - eps))] {
                let r = so3_exp([axis[0] * theta, axis[1] * theta, axis[2] * theta]);
                let phi = so3_log(&r);
                let expected = [
                    axis[0] * signed_angle,
                    axis[1] * signed_angle,
                    axis[2] * signed_angle,
                ];
                let err = ((phi[0] - expected[0]).powi(2)
                    + (phi[1] - expected[1]).powi(2)
                    + (phi[2] - expected[2]).powi(2))
                .sqrt();
                assert!(
                    err < 1e-12,
                    "so3_log at theta = pi {:+.0e} rad: error {err:e} rad (phi {phi:?}, \
                     expected {expected:?})",
                    theta - pi
                );

                let back = so3_exp(phi);
                let mut max_diff = 0.0_f64;
                for i in 0..3 {
                    for j in 0..3 {
                        max_diff = max_diff.max((back[i][j] - r[i][j]).abs());
                    }
                }
                assert!(
                    max_diff < 1e-12,
                    "so3_exp(so3_log(R)) must reconstruct R at theta = pi {:+.0e} rad, \
                     max entry diff {max_diff:e}",
                    theta - pi
                );
            }
        }

        // Exactly pi: both signs of `pi * axis` are logarithms of the same matrix, but the
        // norm must be exactly the principal angle and the reconstruction must hold.
        let r = so3_exp([axis[0] * pi, axis[1] * pi, axis[2] * pi]);
        let phi = so3_log(&r);
        let norm = (phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]).sqrt();
        assert!(
            (norm - pi).abs() < 1e-15,
            "rotation-log norm at exactly pi must be pi, got {norm} (phi {phi:?})"
        );
        let dot = phi[0] * axis[0] + phi[1] * axis[1] + phi[2] * axis[2];
        assert!(
            (dot.abs() - pi).abs() < 1e-15,
            "rotation log at exactly pi must be +/- pi * axis, got dot {dot}"
        );
        let back = so3_exp(phi);
        let mut max_diff = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                max_diff = max_diff.max((back[i][j] - r[i][j]).abs());
            }
        }
        assert!(
            max_diff < 1e-15,
            "so3_exp(so3_log(R)) must reconstruct the exact-pi rotation, max entry diff {max_diff:e}"
        );
    }

    /// `so3_log(I)` is the one residual where the skew part is exactly zero and
    /// `theta / s` would be `0 / 0`. The identity shortcut must return exact zeros.
    /// It must not widen to near-zero rotations either, so a `1e-9` rad rotation
    /// must still round-trip through `so3_exp`.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_SO3_LOG_IDENTITY=1` bypasses the shortcut, so
    /// `so3_log(I)` becomes NaN and this test goes red.
    #[test]
    fn so3_log_of_exact_identity_returns_exact_zero() {
        let phi = so3_log(&MAT3_ID);
        assert_eq!(
            phi,
            [0.0, 0.0, 0.0],
            "so3_log(I) must be exactly zero, got {phi:?}"
        );
        assert_eq!(
            so3_exp([0.0, 0.0, 0.0]),
            MAT3_ID,
            "so3_exp(0) must be the identity"
        );

        // A small but nonzero rotation has `s > 0`; a widened shortcut that returns
        // zero here would lose a 1e-9 rad rotation entirely.
        let axis_in = [0.3_f64, -0.5, 0.8];
        let n =
            (axis_in[0] * axis_in[0] + axis_in[1] * axis_in[1] + axis_in[2] * axis_in[2]).sqrt();
        let small = [
            axis_in[0] / n * 1e-9,
            axis_in[1] / n * 1e-9,
            axis_in[2] / n * 1e-9,
        ];
        let back = so3_log(&so3_exp(small));
        let err = ((back[0] - small[0]).powi(2)
            + (back[1] - small[1]).powi(2)
            + (back[2] - small[2]).powi(2))
        .sqrt();
        assert!(
            err < 1e-15,
            "a 1e-9 rad rotation must survive so3_exp/so3_log, error {err:e}"
        );
    }

    #[test]
    fn wronski_oissr_zero_demosaic_beats_single_frame_snr_and_recovers_rgb() {
        let w = 24;
        let h = 24;
        let pat = CfaPattern::Gbrg;
        let shifts = [
            (0.0, 0.0),
            (0.5, 0.0),
            (0.0, 0.5),
            (0.5, 0.5),
            (1.0, 0.25),
            (0.25, 1.0),
        ];

        // Ground-truth smooth RGB ear-skin gradient
        let gt_rgb = |x: f64, y: f64| -> [f64; 3] {
            [
                0.55 + 0.15 * (x * 0.2).sin(),
                0.38 + 0.10 * (y * 0.25).cos(),
                0.26 + 0.08 * ((x + y) * 0.15).sin(),
            ]
        };

        let mut frames = Vec::new();
        for (fi, &(dx, dy)) in shifts.iter().enumerate() {
            let mut cfa = vec![0.0_f64; w * h];
            for y in 0..h {
                for x in 0..w {
                    let ch = pat.color_at(x, y);
                    // Deterministic zero-mean sensor shot noise
                    let noise = 0.015 * (((x * 31 + y * 17 + fi * 97) as f64).sin());
                    cfa[y * w + x] = gt_rgb((x as f64) - dx, (y as f64) - dy)[ch] + noise;
                }
            }
            frames.push(cfa);
        }
        let refs: Vec<&[f64]> = frames.iter().map(|f| f.as_slice()).collect();
        let fused = wronski_oissr_zero_demosaic_fuse(&refs, &shifts, w, h, pat, 0.65);

        // Compare interior MSE against ground truth
        let mut err_sum = 0.0_f64;
        let mut count = 0usize;
        for y in 3..(h - 3) {
            for x in 3..(w - 3) {
                let g = gt_rgb(x as f64, y as f64);
                let p = fused[y * w + x];
                for c in 0..3 {
                    err_sum += (p[c] - g[c]).powi(2);
                    count += 1;
                }
            }
        }
        let rmse = (err_sum / (count as f64)).sqrt();
        assert!(
            rmse < 0.02,
            "Wronski/OISSR zero-demosaic RMSE too high: {rmse:.4}"
        );
    }

    /// Load fix: the fuse now normalizes `num` in place and returns it (two 50 MP accumulators
    /// instead of three). A constant, unshifted mosaic makes the weighted mean analytic: every
    /// 5x5 splat window covers a full 2x2 Bayer block, so every target pixel receives positive
    /// weight in all three channels and the fused RGB must be the constant everywhere.
    /// Returning the unnormalized accumulator leaves every value scaled by its kernel weight
    /// sum, which this pins down.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_WRONSKI_INPLACE=1` returns the accumulator before the
    /// normalize loop, so the equality below reds.
    #[test]
    fn wronski_fuse_returns_normalized_weighted_mean() {
        let (w, h) = (8usize, 8usize);
        let pat = CfaPattern::Gbrg;
        let value = 0.6_f64;
        let frame = vec![value; w * h];
        let fused = wronski_oissr_zero_demosaic_fuse(&[&frame], &[(0.0, 0.0)], w, h, pat, 0.65);
        assert_eq!(fused.len(), w * h);
        let mut max_dev = 0.0_f64;
        for px in &fused {
            for &v in px {
                max_dev = max_dev.max((v - value).abs());
            }
        }
        println!("wronski in-place fuse: constant {value:.2}, max channel deviation {max_dev:.3e}");
        assert!(
            max_dev < 1e-12,
            "the fuse must return the normalized weighted mean, max deviation {max_dev:.3e}"
        );
    }

    #[test]
    fn chugunov_specular_layer_separation_removes_sliding_glare_and_recovers_micro_depth() {
        let w = 24;
        let h = 24;
        let focal_px = 400.0;
        let true_z_m = 0.25; // 25 cm ear closeup
        // 6-frame handheld tremor baselines up to 3 mm -> 4.8 px parallax at 25 cm!
        let baselines = [
            (0.0000, 0.0000),
            (0.0008, 0.0002),
            (0.0016, -0.0003),
            (0.0024, 0.0004),
            (-0.0012, 0.0006),
            (-0.0020, -0.0005),
        ];

        let diffuse_tex = |x: f64, y: f64| -> f64 {
            0.35 + 0.15 * (x * 0.55).sin() * (y * 0.48).cos() + 0.08 * ((x - y) * 0.35).cos()
        };

        let mut frames = Vec::new();
        for &(bx, by) in &baselines {
            let mut img = vec![0.0_f64; w * h];
            let disp_x = focal_px * bx / true_z_m;
            let disp_y = focal_px * by / true_z_m;
            // Specular highlight slides at 3x different velocity across oily ear skin!
            let spec_cx = 12.0 + 3.2 * disp_x;
            let spec_cy = 12.0 + 3.2 * disp_y;
            for y in 0..h {
                for x in 0..w {
                    let d = diffuse_tex((x as f64) + disp_x, (y as f64) + disp_y);
                    let r2 = ((x as f64) - spec_cx).powi(2) + ((y as f64) - spec_cy).powi(2);
                    let glare = 0.55 * (-r2 / 2.2).exp();
                    img[y * w + x] = d + glare;
                }
            }
            frames.push(img);
        }

        let refs: Vec<&[f64]> = frames.iter().map(|f| f.as_slice()).collect();
        let sep =
            separate_specular_and_micro_depth(&refs, &baselines, w, h, focal_px, 0.15, 0.50, 24);

        // At glare center (12, 12) in frame 0, raw brightness has +0.55 specular spike;
        // separated diffuse must recover true diffuse and isolate glare > 0.35!
        let idx = 12 * w + 12;
        let true_d = diffuse_tex(12.0, 12.0);
        assert!(
            (sep.diffuse[idx] - true_d).abs() < 0.06,
            "diffuse glare removal failed: got {:.3}, expected {:.3}",
            sep.diffuse[idx],
            true_d
        );
        assert!(
            sep.specular[idx] > 0.35,
            "specular glare layer not isolated: got {:.3}",
            sep.specular[idx]
        );

        // Median recovered depth across interior must be close to 0.25 m!
        let mut zs = Vec::new();
        for y in 5..(h - 5) {
            for x in 5..(w - 5) {
                zs.push(sep.depth_m[y * w + x]);
            }
        }
        zs.sort_by(|a, b| a.total_cmp(b));
        let med_z = zs[zs.len() / 2];
        assert!(
            (med_z - true_z_m).abs() < 0.035,
            "micro-baseline depth median {med_z:.4} m drifted from {true_z_m:.4} m"
        );
    }

    #[test]
    fn reference_frame_blur_does_not_bias_the_micro_depth_sweep() {
        // The RAW path replaces frame 0 with the OISSR-fused composite. When the OIS reports
        // no shift while the camera translates (pure translation is not an OIS motion), that
        // composite is the unaligned mean of the burst, i.e. motion-blurred by the parallax.
        // Frame 0 has a zero baseline and carries no disparity, so it must not vote on the
        // depth: the recovered map is identical whether the reference is sharp or blurred.
        let (w, h) = (24usize, 24usize);
        let focal_px = 400.0_f64;
        let true_z_m = 0.25_f64;
        let baselines = [
            (0.0000, 0.0000),
            (0.0008, 0.0002),
            (0.0016, -0.0003),
            (0.0024, 0.0004),
            (-0.0012, 0.0006),
            (-0.0020, -0.0005),
        ];
        let tex = |x: f64, y: f64| -> f64 {
            0.45 + 0.20 * (x * 0.9).sin() * (y * 0.8).cos() + 0.10 * ((x + y) * 0.6).sin()
        };
        let mut frames: Vec<Vec<f64>> = Vec::new();
        for &(bx, by) in &baselines {
            let dx = focal_px * bx / true_z_m;
            let dy = focal_px * by / true_z_m;
            let mut img = vec![0.0_f64; w * h];
            for y in 0..h {
                for x in 0..w {
                    img[y * w + x] = tex(x as f64 + dx, y as f64 + dy);
                }
            }
            frames.push(img);
        }
        let refs: Vec<&[f64]> = frames.iter().map(|f| f.as_slice()).collect();
        let sharp =
            separate_specular_and_micro_depth(&refs, &baselines, w, h, focal_px, 0.15, 0.5, 24);
        let mut blurred_frames = frames.clone();
        for i in 0..w * h {
            blurred_frames[0][i] = frames.iter().map(|f| f[i]).sum::<f64>() / frames.len() as f64;
        }
        let refs_blur: Vec<&[f64]> = blurred_frames.iter().map(|f| f.as_slice()).collect();
        let blurred = separate_specular_and_micro_depth(
            &refs_blur, &baselines, w, h, focal_px, 0.15, 0.5, 24,
        );
        let diffs: Vec<(usize, f64, f64)> = sharp
            .depth_m
            .iter()
            .zip(blurred.depth_m.iter())
            .enumerate()
            .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
            .map(|(i, (&a, &b))| (i, a, b))
            .collect();
        println!(
            "reference-blur depth diffs: {} of {} pixels; first: {:?}",
            diffs.len(),
            w * h,
            diffs.iter().take(8).collect::<Vec<_>>()
        );
        for &(i, a, b) in &diffs {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "depth at pixel {i} (x={}, y={}) depends on the reference frame: sharp {a} vs blurred {b}",
                i % w,
                i / w
            );
        }
        let median = |m: &[f64]| -> f64 {
            let mut zs: Vec<f64> = m.iter().copied().filter(|z| z.is_finite()).collect();
            zs.sort_by(|a, b| a.total_cmp(b));
            zs[zs.len() / 2]
        };
        let med_sharp = median(&sharp.depth_m);
        assert!(
            (med_sharp - true_z_m).abs() < 0.035,
            "sharp-reference depth median {med_sharp:.4} m drifted from {true_z_m:.4} m"
        );
        let med_blur = median(&blurred.depth_m);
        assert!(
            (med_blur - true_z_m).abs() < 0.035,
            "blurred-reference depth median {med_blur:.4} m drifted from {true_z_m:.4} m"
        );
    }

    #[test]
    fn unsupported_border_pixels_are_marked_invalid_not_extrapolated() {
        // A 4 mm baseline at 20 cm moves each sample by 2 px. For pixels near the border the
        // warped sample leaves the image, and bilinear sampling would clamp to the edge and
        // report an extrapolated depth. Those pixels must be NaN so consumers skip them;
        // the supported interior must stay finite.
        let (w, h) = (32usize, 24usize);
        let f = 100.0_f64;
        let z = 0.2_f64;
        let baselines = [(0.0, 0.0), (0.004, 0.0)];
        let tex = |x: f64, y: f64| -> f64 {
            0.5 + 0.20 * (0.7 * x).sin() * (0.6 * y).cos() + 0.08 * (0.31 * (x + y)).sin()
        };
        let mut frames: Vec<Vec<f64>> = Vec::new();
        for &(bx, _) in &baselines {
            let dx = f * bx / z;
            let mut img = vec![0.0_f64; w * h];
            for y in 0..h {
                for x in 0..w {
                    img[y * w + x] = tex(x as f64 + dx, y as f64);
                }
            }
            frames.push(img);
        }
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let sep = separate_specular_and_micro_depth(&refs, &baselines, w, h, f, 0.15, 0.30, 16);
        let row = h / 2;
        assert!(
            sep.depth_m[row * w].is_nan(),
            "border column 0 must be marked invalid, got {}",
            sep.depth_m[row * w]
        );
        assert!(
            sep.depth_m[row * w + 8].is_finite(),
            "supported interior column must stay measured, got {}",
            sep.depth_m[row * w + 8]
        );
        assert!(
            sep.depth_m[(h / 2) * w + w / 2].is_finite(),
            "image centre must stay measured"
        );
    }

    #[test]
    fn tiled_micro_depth_is_bit_exact_with_single_pass() {
        // The plane sweep is per-pixel independent and always samples the full frame,
        // so partitioning into tiles must not change a single bit. This is the
        // invariant that lets the scan front end lift the 262,144-pixel guard.
        let (w, h) = (130usize, 90usize);
        let z = 0.4_f64;
        let f = 150.0_f64;
        let baselines = [(0.0, 0.0), (0.003, 0.0), (0.006, 0.001)];
        let tex = |x: f64, y: f64| -> f64 {
            0.5 + 0.2 * (0.11 * x).sin() * (0.13 * y).cos() + 0.1 * (0.37 * x + 0.21 * y).sin()
        };
        let frames: Vec<Vec<f64>> = baselines
            .iter()
            .map(|&(bx, by)| {
                let mut img = vec![0.0_f64; w * h];
                for y in 0..h {
                    for x in 0..w {
                        let u = x as f64 + f * bx / z;
                        let v = y as f64 + f * by / z;
                        img[y * w + x] = tex(u, v);
                    }
                }
                img
            })
            .collect();
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let plain = separate_specular_and_micro_depth(&refs, &baselines, w, h, f, 0.25, 0.6, 12);
        let tiled =
            separate_specular_and_micro_depth_tiled(&refs, &baselines, w, h, f, 0.25, 0.6, 12, 48);
        for (name, a, b) in [
            ("depth", &plain.depth_m, &tiled.depth_m),
            ("diffuse", &plain.diffuse, &tiled.diffuse),
            ("specular", &plain.specular, &tiled.specular),
        ] {
            assert_eq!(a.len(), b.len());
            for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "{name} differs at pixel {i}: {va} vs {vb}"
                );
            }
        }
    }

    /// Frames beyond `baselines_m.len()` have no baseline and are never sampled by the
    /// sweep's `zip`. They must not contribute consensus slots either: passing six luma
    /// frames with three baselines must be bit-identical to passing those three frames
    /// alone. The pre-fix `n_cons = k_frames - cons_start` sorted never-written `vals`
    /// slots (stale zeros left from the previous patch) into the trimmed cost, so the
    /// extra frames silently changed the recovered layers.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_BURST_STALE_CONSENSUS=1` restores the stale-slot count,
    /// so the equality below reds.
    #[test]
    fn frames_without_baselines_do_not_vote_through_stale_consensus_slots() {
        let (w, h) = (24usize, 24usize);
        let f = 400.0_f64;
        let z = 0.25_f64; // 25 cm ear closeup
        let baselines = [(0.0, 0.0), (0.0008, 0.0002), (0.0016, -0.0003)];
        let tex = |x: f64, y: f64| -> f64 {
            0.45 + 0.20 * (0.9 * x).sin() * (0.8 * y).cos() + 0.10 * (0.6 * (x + y)).sin()
        };
        let frame = |k: usize, bx: f64, by: f64| -> Vec<f64> {
            let dx = f * bx / z;
            let dy = f * by / z;
            (0..w * h)
                .map(|i| tex((i % w) as f64 + dx + 0.37 * k as f64, (i / w) as f64 + dy))
                .collect()
        };
        let mut frames: Vec<Vec<f64>> = baselines
            .iter()
            .enumerate()
            .map(|(k, &(bx, by))| frame(k, bx, by))
            .collect();
        // Extra luma frames with no baseline entry: never sampled by the sweep, so they must
        // not move a single output bit.
        frames.push(frame(3, 0.0004, 0.0004));
        frames.push(frame(4, -0.0006, 0.0001));
        frames.push(frame(5, 0.0002, -0.0005));

        let refs_all: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let refs_three: Vec<&[f64]> = frames[..baselines.len()]
            .iter()
            .map(|v| v.as_slice())
            .collect();
        let all = separate_specular_and_micro_depth(&refs_all, &baselines, w, h, f, 0.15, 0.50, 24);
        let three =
            separate_specular_and_micro_depth(&refs_three, &baselines, w, h, f, 0.15, 0.50, 24);
        for (name, a, b) in [
            ("depth", &all.depth_m, &three.depth_m),
            ("diffuse", &all.diffuse, &three.diffuse),
            ("specular", &all.specular, &three.specular),
        ] {
            assert_eq!(a.len(), b.len());
            for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "{name} at pixel {i}: a frame without a baseline changed the output \
                     ({va} vs {vb})"
                );
            }
        }
    }

    /// Bang-bang hand acceleration (`+a` for `t < T/2`, `-a` afterwards) sampled at the
    /// interval boundaries. It has an exactly zero time-weighted mean (unbiased gravity
    /// estimate) and an exactly integrable piecewise-quadratic displacement.
    fn bang_bang_imu(
        accel_axis: usize,
        g_meas: [f64; 3],
        a_peak: f64,
        t_end_ns: i64,
    ) -> (Vec<ImuGyroSample>, Vec<ImuAccelSample>) {
        let dt = 2_000_000_i64;
        let half = t_end_ns / 2;
        let mut gyro = Vec::new();
        let mut accel = Vec::new();
        let mut t = 0_i64;
        while t <= t_end_ns {
            gyro.push(ImuGyroSample {
                t_ns: t,
                wx: 0.0,
                wy: 0.0,
                wz: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            });
            let mut a = [0.0_f64; 3];
            a[accel_axis] = if t < half { a_peak } else { -a_peak };
            accel.push(ImuAccelSample {
                t_ns: t,
                ax: a[0] + g_meas[0],
                ay: a[1] + g_meas[1],
                az: a[2] + g_meas[2],
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            });
            t += dt;
        }
        (gyro, accel)
    }

    fn bang_bang_displacement(t: f64, a_peak: f64, t_end: f64) -> f64 {
        let half = 0.5 * t_end;
        if t <= half {
            0.5 * a_peak * t * t
        } else {
            let tau = t - half;
            0.5 * a_peak * half * half + a_peak * half * tau - 0.5 * a_peak * tau * tau
        }
    }

    #[test]
    fn gravity_compensation_recovers_a_small_translation_with_gravity_on_x() {
        let t_end_ns = 40_000_000_i64;
        let a_peak = 0.5_f64;
        // Accelerometer rest reading points along +X: physical gravity is -9.81 X.
        let (gyro, accel) = bang_bang_imu(0, [9.81, 0.0, 0.0], a_peak, t_end_ns);
        let g = estimate_gravity_body0(&gyro, &accel, 0, t_end_ns).expect("gravity estimate");
        assert!(
            (g[0] - 9.81).abs() < 1e-9 && g[1].abs() < 1e-12 && g[2].abs() < 1e-12,
            "gravity in frame-0 axes must be the rest reading (+9.81, 0, 0), got {g:?}"
        );
        for k in 0..=4 {
            let tk = k as i64 * 10_000_000;
            let pre = preintegrate_imu_manifold_with_gravity(&gyro, &accel, 0, tk, g);
            let expect = bang_bang_displacement(tk as f64 * 1e-9, a_peak, t_end_ns as f64 * 1e-9);
            assert!(
                (pre.delta_p[0] - expect).abs() < 1e-9,
                "frame {k}: compensated baseline {:.9} m != true {:.9} m",
                pre.delta_p[0],
                expect
            );
            assert!(
                pre.delta_p[1].abs() < 1e-12 && pre.delta_p[2].abs() < 1e-12,
                "frame {k}: cross-axis leakage ({:.3e}, {:.3e})",
                pre.delta_p[1],
                pre.delta_p[2]
            );
            if tk > 0 {
                let raw = preintegrate_imu_manifold(&gyro, &accel, 0, tk);
                assert!(
                    (raw.delta_p[0] - expect).abs() > 1e-4,
                    "raw preintegration must carry the gravity term (frame {k})"
                );
            }
        }
    }

    #[test]
    fn gravity_compensation_recovers_a_small_translation_with_gravity_on_y() {
        let t_end_ns = 40_000_000_i64;
        let a_peak = 0.5_f64;
        // Gravity rest reading along +Y while the true translation is along X: the
        // compensation must rotate/estimate per axis and not leak Y gravity into X.
        let (gyro, accel) = bang_bang_imu(0, [0.0, 9.81, 0.0], a_peak, t_end_ns);
        let g = estimate_gravity_body0(&gyro, &accel, 0, t_end_ns).expect("gravity estimate");
        assert!(
            g[0].abs() < 1e-12 && (g[1] - 9.81).abs() < 1e-9 && g[2].abs() < 1e-12,
            "gravity in frame-0 axes must be (0, +9.81, 0), got {g:?}"
        );
        for k in 0..=4 {
            let tk = k as i64 * 10_000_000;
            let pre = preintegrate_imu_manifold_with_gravity(&gyro, &accel, 0, tk, g);
            let expect = bang_bang_displacement(tk as f64 * 1e-9, a_peak, t_end_ns as f64 * 1e-9);
            assert!(
                (pre.delta_p[0] - expect).abs() < 1e-9,
                "frame {k}: compensated X baseline {:.9} m != true {:.9} m",
                pre.delta_p[0],
                expect
            );
            assert!(
                pre.delta_p[1].abs() < 1e-9,
                "frame {k}: Y gravity leaked into the baseline ({:.3e} m)",
                pre.delta_p[1]
            );
        }
    }

    /// Gravity is a mean of accelerometer specific force; a gyro-only window has nothing to
    /// average. The estimator must say `None` so the caller can fall back to raw
    /// preintegration instead of treating `sample_accel_nearest`'s zero fallback as a
    /// measured `(0, 0, 0)` rest reading.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_BURST_GRAVITY_NO_ACCEL=1` restores the old zero estimate,
    /// so the second assertion below reds.
    #[test]
    fn gravity_estimate_is_unavailable_without_accelerometer_samples() {
        let t_end_ns = 40_000_000_i64;
        let (gyro, accel) = bang_bang_imu(0, [9.81, 0.0, 0.0], 0.5, t_end_ns);
        let measured = estimate_gravity_body0(&gyro, &accel, 0, t_end_ns)
            .expect("accelerometer-backed window must yield a rest reading");
        assert!((measured[0] - 9.81).abs() < 1e-9, "got {measured:?}");
        assert_eq!(
            estimate_gravity_body0(&gyro, &[], 0, t_end_ns),
            None,
            "a gyro-only window measures no specific force; the zero fallback must not be \
             reported as gravity"
        );
    }

    #[test]
    fn resting_burst_with_gravity_on_x_has_no_baseline_after_compensation() {
        let t_end_ns = 40_000_000_i64;
        let (gyro, accel) = bang_bang_imu(0, [9.81, 0.0, 0.0], 0.0, t_end_ns);
        let g = estimate_gravity_body0(&gyro, &accel, 0, t_end_ns).expect("gravity estimate");
        let pre = preintegrate_imu_manifold_with_gravity(&gyro, &accel, 0, t_end_ns, g);
        assert!(
            pre.delta_p[0].abs() < 1e-9 && pre.delta_p[1].abs() < 1e-12,
            "resting burst must have zero baseline, got {:.6e} m",
            pre.delta_p[0]
        );
        let raw = preintegrate_imu_manifold(&gyro, &accel, 0, t_end_ns);
        // The raw specific-force integral reads +9.81 along X and accumulates the phantom
        // +0.5*9.81*T^2 = +7.848 mm shift that the compensation removes.
        assert!(
            (raw.delta_p[0] - 0.5 * 9.81 * 0.04 * 0.04).abs() < 1e-6,
            "raw preintegration must show the +0.5*g*T^2 = +7.848 mm phantom shift, got {:.6e}",
            raw.delta_p[0]
        );
    }

    /// Render a textured fronto-parallel plane at `z0` as seen by frame `k` with rotation
    /// `r = R_0k` and translation `(bx, by)`; inverse ray-plane intersection, exact pinhole.
    #[allow(clippy::too_many_arguments)]
    fn render_rotated_plane(
        w: usize,
        h: usize,
        f: f64,
        cx: f64,
        cy: f64,
        z0: f64,
        r: &Mat3,
        bx: f64,
        by: f64,
    ) -> Vec<f64> {
        let tex = |x: f64, y: f64| -> f64 {
            0.5 + 0.22 * (0.21 * x).sin() * (0.17 * y).cos() + 0.12 * (0.31 * (x + y)).sin()
        };
        let mut img = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let dk = [(x as f64 - cx) / f, (y as f64 - cy) / f, 1.0];
                let d0 = mat3_vec(r, dk);
                let s = z0 / d0[2];
                let p0 = [s * d0[0] + bx, s * d0[1] + by, z0];
                img[y * w + x] = tex(f * p0[0] / p0[2] + cx, f * p0[1] / p0[2] + cy);
            }
        }
        img
    }

    fn median_depth(sep: &BurstLayerSeparation, w: usize, h: usize) -> f64 {
        let mut zs: Vec<f64> = Vec::new();
        for y in (h / 4)..(3 * h / 4) {
            for x in (w / 4)..(3 * w / 4) {
                let z = sep.depth_m[y * w + x];
                // NaN marks a pixel whose disparity search leaves the frame: no measurement.
                if z.is_finite() {
                    zs.push(z);
                }
            }
        }
        zs.sort_by(|a, b| a.total_cmp(b));
        zs[zs.len() / 2]
    }

    #[test]
    fn rotation_warp_prevents_yaw_from_being_read_as_parallax() {
        let (w, h) = (96usize, 64usize);
        let f = 120.0_f64;
        let cx = 0.5 * (w as f64 - 1.0);
        let cy = 0.5 * (h as f64 - 1.0);
        let z0 = 0.30_f64;
        let n = 4usize;
        let rots: Vec<Mat3> = (0..n)
            .map(|k| so3_exp([0.0, 0.02 * k as f64, 0.0]))
            .collect();
        let base: Vec<(f64, f64)> = (0..n).map(|k| (0.0002 * k as f64, 0.0)).collect();
        let frames: Vec<Vec<f64>> = (0..n)
            .map(|k| render_rotated_plane(w, h, f, cx, cy, z0, &rots[k], base[k].0, base[k].1))
            .collect();
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();

        let warped = separate_specular_and_micro_depth_with_rot(
            &refs, &base, &rots, cx, cy, w, h, f, 0.15, 0.50, 32,
        );
        let med = median_depth(&warped, w, h);
        assert!(
            (med - z0).abs() < 0.02,
            "rotation-compensated sweep must recover {z0:.3} m, got {med:.4} m"
        );

        // Same frames, translation-only sweep (identity rotations): 2.4 px of yaw at the
        // last frame is misread as parallax and drives the estimate to the sweep floor.
        let naive = separate_specular_and_micro_depth(&refs, &base, w, h, f, 0.15, 0.50, 32);
        let naive_med = median_depth(&naive, w, h);
        assert!(
            (naive_med - z0).abs() > 0.05,
            "translation-only sweep should misread rotation; got {naive_med:.4} m"
        );
    }

    /// A pure-rotation burst has no translation baseline: every frame sees the same
    /// textured plane from a rotated camera, and the reference frame's pose is the
    /// identity (`R_00 = I`). With the `R_0k^T` warp applied, the aligned consensus
    /// must reproduce the reference frame's `diffuse` layer up to bilinear resampling
    /// of the rotated views: the fixture's measured worst interior deviation is
    /// 3.1e-3 (16 px margin, 0.10 rad yaw on the last frame, 13.2 px of warp), so the
    /// assertion allows 1e-2. The identity-pose assumption (no warp) leaves the yaw
    /// misaligned by up to 0.58 luma and reds this test.
    ///
    /// Sabotage: `ABRAS_SABOTAGE_BURST_IDENTITY=1` forces the identity-pose (unwarped)
    /// path and turns this test red.
    #[test]
    fn pure_rotation_burst_reproduces_the_reference_frame_at_identity_pose() {
        let (w, h) = (96usize, 64usize);
        let f = 120.0_f64;
        let cx = 0.5 * (w as f64 - 1.0);
        let cy = 0.5 * (h as f64 - 1.0);
        let z0 = 0.30_f64;
        let n = 6usize;
        let rots: Vec<Mat3> = (0..n)
            .map(|k| so3_exp([0.0, 0.02 * k as f64, 0.0]))
            .collect();
        let baselines = vec![(0.0_f64, 0.0_f64); n];
        let frames: Vec<Vec<f64>> = (0..n)
            .map(|k| render_rotated_plane(w, h, f, cx, cy, z0, &rots[k], 0.0, 0.0))
            .collect();
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();

        let sep = separate_specular_and_micro_depth_with_rot(
            &refs, &baselines, &rots, cx, cy, w, h, f, 0.15, 0.50, 32,
        );

        // Interior only: the last frame's 0.10 rad yaw moves warped samples by up to
        // 13.2 px inside this margin, and the margin keeps all of them in frame.
        let margin = 16usize;
        let mut max_diff = 0.0_f64;
        let mut max_spec = 0.0_f64;
        for y in margin..(h - margin) {
            for x in margin..(w - margin) {
                let i = y * w + x;
                max_diff = max_diff.max((sep.diffuse[i] - frames[0][i]).abs());
                max_spec = max_spec.max(sep.specular[i].abs());
            }
        }
        println!(
            "pure-rotation identity-pose burst: max diffuse deviation {max_diff:.3e}, \
             max specular {max_spec:.3e}"
        );
        assert!(
            max_diff < 1e-2,
            "pure-rotation burst must reproduce the reference frame, \
             max diffuse deviation {max_diff:.3e}"
        );
        assert!(
            max_spec < 1e-2,
            "a pure-rotation burst carries no sliding glare, max specular {max_spec:.3e}"
        );
    }

    /// The tiled sweep is a pure work partition in the rotation-warped path too: each pixel's
    /// plane sweep is independent and samples the full frame, so `_tiled_with_rot` must be
    /// bit-identical to `_with_rot`. The CLI uses the tiled form for captures above the
    /// single-pass pixel budget, so a tile-dependent warp would silently change high-res depth.
    #[test]
    fn tiled_rotation_micro_depth_is_bit_exact_with_single_pass() {
        let (w, h) = (96usize, 64usize);
        let f = 120.0_f64;
        let cx = 0.5 * (w as f64 - 1.0);
        let cy = 0.5 * (h as f64 - 1.0);
        let z0 = 0.30_f64;
        let n = 4usize;
        let rots: Vec<Mat3> = (0..n)
            .map(|k| so3_exp([0.0, 0.02 * k as f64, 0.0]))
            .collect();
        let base: Vec<(f64, f64)> = (0..n).map(|k| (0.0002 * k as f64, 0.0)).collect();
        let frames: Vec<Vec<f64>> = (0..n)
            .map(|k| render_rotated_plane(w, h, f, cx, cy, z0, &rots[k], base[k].0, base[k].1))
            .collect();
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let single = separate_specular_and_micro_depth_with_rot(
            &refs, &base, &rots, cx, cy, w, h, f, 0.15, 0.50, 16,
        );
        // Tile sizes that divide neither dimension (1 px, 7, 13) plus one larger than the
        // frame (a single tile), covering both step remainders and the 1-px extreme.
        for tile_px in [1usize, 7, 13, 1000] {
            let tiled = separate_specular_and_micro_depth_tiled_with_rot(
                &refs, &base, &rots, cx, cy, w, h, f, 0.15, 0.50, 16, tile_px,
            );
            for (name, a, b) in [
                ("depth", &single.depth_m, &tiled.depth_m),
                ("diffuse", &single.diffuse, &tiled.diffuse),
                ("specular", &single.specular, &tiled.specular),
            ] {
                assert_eq!(a.len(), b.len());
                for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
                    assert_eq!(
                        va.to_bits(),
                        vb.to_bits(),
                        "{name} differs at pixel {i} with tile_px {tile_px}: {va} vs {vb}"
                    );
                }
            }
        }
    }

    #[test]
    fn parabolic_subplane_refinement_beats_the_plane_grid() {
        let (w, h) = (96usize, 64usize);
        let f = 120.0_f64;
        let z_min = 0.15_f64;
        let z_max = 0.35_f64;
        let n_planes = 48usize;
        let inv_min = 1.0 / z_max;
        let inv_max = 1.0 / z_min;
        let dinv = (inv_max - inv_min) / ((n_planes - 1) as f64);
        // Midpoint between grid planes 14 and 15: the nearest-plane error is half a step.
        let z_true = 1.0 / (inv_min + 14.5 * dinv);
        let nearest_plane_err = 0.5 * dinv * z_true * z_true;
        assert!(
            nearest_plane_err > 2.0e-3,
            "grid must be coarse enough to test"
        );
        let baselines = [
            (0.0, 0.0),
            (0.0004, 0.0),
            (0.0008, 0.0001),
            (0.0012, -0.0001),
        ];
        let tex = |x: f64, y: f64| -> f64 {
            0.5 + 0.2 * (0.17 * x).sin() * (0.13 * y).cos() + 0.1 * (0.29 * (x + y)).sin()
        };
        let frames: Vec<Vec<f64>> = baselines
            .iter()
            .map(|&(bx, by)| {
                let mut img = vec![0.0_f64; w * h];
                for y in 0..h {
                    for x in 0..w {
                        img[y * w + x] =
                            tex(x as f64 + f * bx / z_true, y as f64 + f * by / z_true);
                    }
                }
                img
            })
            .collect();
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let sep =
            separate_specular_and_micro_depth(&refs, &baselines, w, h, f, z_min, z_max, n_planes);
        let med = median_depth(&sep, w, h);
        let err = (med - z_true).abs();
        println!(
            "sub-plane: z_true={z_true:.5} m, nearest-plane bound={:.4} mm, recovered={med:.5} m, err={:.4} mm",
            nearest_plane_err * 1e3,
            err * 1e3
        );
        assert!(
            err < 0.5 * nearest_plane_err,
            "parabolic refinement must beat the half-step bound {:.4} mm; err {:.4} mm",
            nearest_plane_err * 1e3,
            err * 1e3
        );
    }

    // --- Flat / defocused burst gate fixtures ------------------------------------------

    const FLAT_BURST_BASELINES: [(f64, f64); 6] = [
        (0.0, 0.0),
        (0.0004, 0.0001),
        (0.0008, -0.0002),
        (0.0010, 0.0002),
        (-0.0006, 0.0003),
        (-0.0008, -0.0002),
    ];

    /// Render a fronto-parallel plane at `z_m` as seen by each burst frame: frame `k`
    /// samples the texture shifted by `f * baseline / z` pixels.
    fn render_burst<F: Fn(f64, f64) -> f64>(
        tex: F,
        baselines: &[(f64, f64)],
        w: usize,
        h: usize,
        focal_px: f64,
        z_m: f64,
    ) -> Vec<Vec<f64>> {
        baselines
            .iter()
            .map(|&(bx, by)| {
                let dx = focal_px * bx / z_m;
                let dy = focal_px * by / z_m;
                let mut img = vec![0.0_f64; w * h];
                for y in 0..h {
                    for x in 0..w {
                        img[y * w + x] = tex(x as f64 + dx, y as f64 + dy);
                    }
                }
                img
            })
            .collect()
    }

    /// Call the plane sweep with an explicit flat-gate setting, bypassing the process env.
    #[allow(clippy::too_many_arguments)]
    fn burst_separation_with_flat_gate(
        frames: &[Vec<f64>],
        baselines: &[(f64, f64)],
        w: usize,
        h: usize,
        focal_px: f64,
        z_min_m: f64,
        z_max_m: f64,
        n_depth_planes: usize,
        flat_gate: bool,
    ) -> BurstLayerSeparation {
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let mut depth_m = vec![0.0_f64; w * h];
        let mut diffuse = vec![0.0_f64; w * h];
        let mut specular = vec![0.0_f64; w * h];
        micro_depth_rect_with_flat_gate(
            &refs,
            baselines,
            &[],
            0.5 * (w as f64 - 1.0),
            0.5 * (h as f64 - 1.0),
            w,
            h,
            0,
            w,
            0,
            h,
            focal_px,
            z_min_m,
            z_max_m,
            n_depth_planes,
            &mut depth_m,
            &mut diffuse,
            &mut specular,
            flat_gate,
        );
        BurstLayerSeparation {
            diffuse,
            specular,
            depth_m,
        }
    }

    /// Separable Gaussian blur of a texture evaluated on a padded grid, so the cropped frame
    /// never sees the clamped border. Synthesizes a defocused (low-pass) burst frame.
    fn blur_frame_padded<F: Fn(f64, f64) -> f64>(
        tex: F,
        w: usize,
        h: usize,
        sigma: f64,
    ) -> Vec<f64> {
        let r = (3.0 * sigma) as isize;
        let mut kernel: Vec<f64> = (-r..=r)
            .map(|d| (-((d * d) as f64) / (2.0 * sigma * sigma)).exp())
            .collect();
        let weight: f64 = kernel.iter().sum();
        for k in kernel.iter_mut() {
            *k /= weight;
        }
        let pw = w + 2 * r as usize;
        let ph = h + 2 * r as usize;
        let mut src = vec![0.0_f64; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                src[y * pw + x] = tex(x as f64 - r as f64, y as f64 - r as f64);
            }
        }
        let mut tmp = vec![0.0_f64; pw * ph];
        for y in 0..ph {
            for x in 0..pw {
                let mut acc = 0.0_f64;
                for (i, &kw) in kernel.iter().enumerate() {
                    let sx = (x as isize + i as isize - r).clamp(0, pw as isize - 1) as usize;
                    acc += kw * src[y * pw + sx];
                }
                tmp[y * pw + x] = acc;
            }
        }
        let mut out = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let px = x + r as usize;
                let mut acc = 0.0_f64;
                for (i, &kw) in kernel.iter().enumerate() {
                    let sy = (y as isize + i as isize).clamp(0, ph as isize - 1) as usize;
                    acc += kw * tmp[sy * pw + px];
                }
                out[y * w + x] = acc;
            }
        }
        out
    }

    #[test]
    fn flat_burst_is_masked_to_nan_depths() {
        // Constant and slightly-noisy flat bursts carry no 3x3-scale texture, so no depth
        // plane can be discriminated. Every depth must be NaN (the support mask's convention;
        // diffuse/specular stay written).
        let (w, h) = (32usize, 32usize);
        let f = 400.0_f64;
        let z = 0.25_f64;
        let baselines = FLAT_BURST_BASELINES;
        let constant = render_burst(|_, _| 0.5, &baselines, w, h, f, z);
        let noisy = render_burst(
            |x, y| 0.5 + 0.0015 * (31.0 * x + 17.0 * y).sin(),
            &baselines,
            w,
            h,
            f,
            z,
        );
        for (name, frames) in [("constant", constant), ("slightly-noisy", noisy)] {
            // Public path: it reads `ABRAS_SABOTAGE_BURST_FLAT`, so the red leg is this same
            // assertion failing under the sabotage environment.
            let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
            let sep = separate_specular_and_micro_depth(&refs, &baselines, w, h, f, 0.20, 0.30, 24);
            let n_nan = sep.depth_m.iter().filter(|d| d.is_nan()).count();
            let finite: Vec<f64> = sep
                .depth_m
                .iter()
                .copied()
                .filter(|d| d.is_finite())
                .take(4)
                .collect();
            println!(
                "{name} flat burst: {n_nan}/{} depth NaNs; first finite depths {finite:?}",
                w * h
            );
            assert_eq!(
                n_nan,
                w * h,
                "{name} flat burst has no resolvable texture; every depth must be NaN"
            );
            assert!(sep.diffuse.iter().all(|v| v.is_finite()));
            assert!(sep.specular.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn textured_burst_keeps_finite_depths_under_the_flat_gate() {
        // Pinna-like texture must pass the gate untouched: the gated depth map is
        // bit-identical to the pre-gate map (NaN included).
        let (w, h) = (32usize, 32usize);
        let f = 400.0_f64;
        let z = 0.25_f64;
        let baselines = FLAT_BURST_BASELINES;
        let frames = render_burst(
            |x, y| {
                0.35 + 0.15 * (0.55 * x).sin() * (0.48 * y).cos() + 0.08 * (0.35 * (x - y)).cos()
            },
            &baselines,
            w,
            h,
            f,
            z,
        );
        let gated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, true);
        let ungated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, false);
        let finite = gated.depth_m.iter().filter(|d| d.is_finite()).count();
        println!(
            "textured burst: flat gate finite={finite}/{}; gate-off finite={}",
            w * h,
            ungated.depth_m.iter().filter(|d| d.is_finite()).count()
        );
        assert!(
            finite >= 700,
            "pinna-like texture must keep its depth, finite={finite}"
        );
        for (i, (&a, &b)) in gated.depth_m.iter().zip(ungated.depth_m.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "flat gate changed a textured depth at pixel {i} (x={}, y={}): {a} vs {b}",
                i % w,
                i / w
            );
        }
    }

    #[test]
    fn defocused_low_pass_burst_is_masked_to_nan_depths() {
        // A sigma-2 px defocus removes all 3x3-scale contrast from a high-frequency
        // texture: the surviving low-pass signal cannot resolve disparity, so the depth
        // must be NaN even though the pre-gate sweep reports finite values.
        let (w, h) = (32usize, 32usize);
        let f = 400.0_f64;
        let z = 0.25_f64;
        let baselines = FLAT_BURST_BASELINES;
        let hi_freq = |x: f64, y: f64| 0.5 + 0.15 * (1.8 * x).sin() * (1.7 * y).sin();
        let frames: Vec<Vec<f64>> = baselines
            .iter()
            .map(|&(bx, by)| {
                let dx = f * bx / z;
                let dy = f * by / z;
                blur_frame_padded(|x, y| hi_freq(x + dx, y + dy), w, h, 2.0)
            })
            .collect();
        let gated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, true);
        let ungated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, false);
        let n_nan = gated.depth_m.iter().filter(|d| d.is_nan()).count();
        println!(
            "defocused burst: {n_nan}/{} depth NaNs; gate-off finite={}",
            w * h,
            ungated.depth_m.iter().filter(|d| d.is_finite()).count()
        );
        assert_eq!(
            n_nan,
            w * h,
            "sigma-2 px defocus leaves no 3x3 texture; every depth must be NaN"
        );
    }

    #[test]
    fn flat_gate_sabotage_restores_old_finite_depth_behavior() {
        // The explicit `flat_gate = false` path is what `ABRAS_SABOTAGE_BURST_FLAT=1`
        // selects: the pre-gate behaviour, where a textureless patch reports the first
        // sweep plane (the far end of the inverse-depth window) instead of NaN. This is
        // the red leg of the flat-burst test without racing on the process env.
        let (w, h) = (32usize, 32usize);
        let f = 400.0_f64;
        let z = 0.25_f64;
        let baselines = FLAT_BURST_BASELINES;
        let frames = render_burst(|_, _| 0.5, &baselines, w, h, f, z);
        let gated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, true);
        let ungated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, false);
        let finite: Vec<f64> = ungated
            .depth_m
            .iter()
            .copied()
            .filter(|d| d.is_finite())
            .collect();
        println!(
            "sabotage bypass: gate-on NaNs={}/{}, gate-off finite={}/{} (depth {:.6} m)",
            gated.depth_m.iter().filter(|d| d.is_nan()).count(),
            w * h,
            finite.len(),
            w * h,
            finite.first().copied().unwrap_or(f64::NAN)
        );
        assert_eq!(
            gated.depth_m.iter().filter(|d| d.is_nan()).count(),
            w * h,
            "gate on: flat burst is fully masked"
        );
        assert!(
            finite.len() >= 700,
            "gate off (sabotage) must report finite depths on a flat burst, got {}",
            finite.len()
        );
        // The old behaviour ties at every plane and takes the first one: every finite
        // depth sits at the far end of the window and carries no information.
        let far = finite[0];
        assert!((far - 0.30).abs() < 1e-9, "first plane is z_max, got {far}");
        assert!(finite.iter().all(|&d| (d - far).abs() < 1e-12));
    }

    #[test]
    fn single_frame_burst_has_no_disparity_and_is_gated_to_nan() {
        // One frame cannot triangulate: with fewer than two consensus samples the trimmed
        // variance is identically zero at every plane, so even a textured burst has no
        // measurable depth. The gate must mark every pixel invalid; the sabotaged pre-gate
        // path still reports its unconstrained finite depths.
        let (w, h) = (16usize, 16usize);
        let f = 400.0_f64;
        let baselines = [(0.0, 0.0)];
        let frames = render_burst(
            |x, y| 0.35 + 0.15 * (0.55 * x).sin() * (0.48 * y).cos(),
            &baselines,
            w,
            h,
            f,
            0.25,
        );
        let gated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, true);
        let ungated =
            burst_separation_with_flat_gate(&frames, &baselines, w, h, f, 0.20, 0.30, 24, false);
        println!(
            "single-frame burst: gate-on NaNs={}/{}; gate-off finite={}/{}",
            gated.depth_m.iter().filter(|d| d.is_nan()).count(),
            w * h,
            ungated.depth_m.iter().filter(|d| d.is_finite()).count(),
            w * h
        );
        assert_eq!(
            gated.depth_m.iter().filter(|d| d.is_nan()).count(),
            w * h,
            "one frame cannot resolve disparity; every depth must be NaN"
        );
        assert!(
            ungated.depth_m.iter().any(|d| d.is_finite()),
            "gate off keeps the old (unconstrained) finite-depth behaviour"
        );
    }

    /// A gyro stream whose adjacent samples run backwards inside the window has no valid
    /// time base: the current loop silently skips the reversed interval and integrates the
    /// rest, returning a usable-looking state with a short `dt_s`. The window must instead be
    /// refused as a whole (zero state, `valid == false`) so callers cannot use the partial
    /// integration.
    #[test]
    fn preintegration_refuses_a_reversed_gyro_interval() {
        let dt = 2_000_000_i64;
        let mut gyro: Vec<ImuGyroSample> = (0..=150_i64)
            .map(|k| ImuGyroSample {
                t_ns: k * dt,
                wx: 0.2,
                wy: 0.0,
                wz: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            })
            .collect();
        let accel: Vec<ImuAccelSample> = (0..=150_i64)
            .map(|k| ImuAccelSample {
                t_ns: k * dt,
                ax: 0.0,
                ay: 0.0,
                az: 9.81,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            })
            .collect();
        // One out-of-order pair at 120 ms, well inside the 0..300 ms window.
        gyro.swap(60, 61);
        let pre = preintegrate_imu_manifold(&gyro, &accel, 0, 300_000_000);
        // RED-FIRST (temporary): `valid` does not exist before the fix; the red run asserts
        // the observable zero state, and the `valid` assertion is restored with the fix.
        println!(
            "reversed interval: dt={} samples={}",
            pre.dt_s, pre.samples_used
        );
        assert_eq!(
            pre.samples_used, 0,
            "a reversed gyro interval must refuse the whole window, not integrate the rest"
        );
        assert_eq!(pre.dt_s, 0.0, "a refused window reports no integrated time");
    }

    /// A 50 ms hole in an otherwise 500 Hz gyro stream is packet loss, not a sampling rate.
    /// The midpoint scheme currently treats the two boundary samples as one 50 ms interval
    /// and integrates the endpoint-average rate across the dropout. The window must be
    /// refused by the named [`MAX_IMU_GAP_NS`] bound instead.
    #[test]
    fn imu_dropout_is_refused_not_bridged() {
        let dt = 2_000_000_i64;
        // Samples dropped between 50 ms and 100 ms: the surviving neighbours are 24 and 50,
        // i.e. a 52 ms hole at 500 Hz.
        let gyro: Vec<ImuGyroSample> = (0..=150_i64)
            .filter(|&k| !(25..50).contains(&k))
            .map(|k| ImuGyroSample {
                t_ns: k * dt,
                wx: 0.2,
                wy: 0.0,
                wz: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            })
            .collect();
        let accel: Vec<ImuAccelSample> = (0..=150_i64)
            .map(|k| ImuAccelSample {
                t_ns: k * dt,
                ax: 0.0,
                ay: 0.0,
                az: 9.81,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            })
            .collect();
        let pre = preintegrate_imu_manifold(&gyro, &accel, 0, 300_000_000);
        // RED-FIRST (temporary): see `preintegration_refuses_a_reversed_gyro_interval`.
        println!("dropout: dt={} samples={}", pre.dt_s, pre.samples_used);
        assert_eq!(
            pre.samples_used, 0,
            "a 52 ms IMU dropout must be refused, not bridged by one midpoint interval"
        );
        assert_eq!(pre.dt_s, 0.0, "a refused window reports no integrated time");
    }

    /// Timestamps near the i64 extremes must not overflow the subtraction in the nearest
    /// accelerometer search, the preintegration interval length, or the OIS bracket span.
    /// The window is refused, and the helper queries stay finite and panic-free.
    #[test]
    fn preintegration_handles_extreme_timestamps() {
        let gyro = [
            ImuGyroSample {
                t_ns: i64::MIN,
                wx: 0.1,
                wy: 0.0,
                wz: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            },
            ImuGyroSample {
                t_ns: i64::MAX,
                wx: 0.1,
                wy: 0.0,
                wz: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            },
        ];
        let accel = [
            ImuAccelSample {
                t_ns: i64::MIN,
                ax: 1.0,
                ay: 0.0,
                az: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            },
            ImuAccelSample {
                t_ns: i64::MAX,
                ax: 2.0,
                ay: 0.0,
                az: 0.0,
                bx: 0.0,
                by: 0.0,
                bz: 0.0,
            },
        ];
        let pre = preintegrate_imu_manifold(&gyro, &accel, i64::MIN, i64::MAX);
        // RED-FIRST (temporary): see `preintegration_refuses_a_reversed_gyro_interval`.
        println!(
            "extreme timestamps: dt={} samples={}",
            pre.dt_s, pre.samples_used
        );
        assert_eq!(pre.samples_used, 0, "an unbounded window must be refused");
        assert_eq!(pre.dt_s, 0.0, "a refused window reports no integrated time");
        // Nearest sample to t = 0: i64::MAX is 2^63-1 away, i64::MIN is 2^63 away.
        let nearest = sample_accel_nearest(&accel, 0);
        assert!(
            (nearest[0] - 2.0).abs() < 1e-12,
            "nearest-accelerometer search must not overflow; got {nearest:?}"
        );
        let (dx, dy) = interpolate_ois_at_scanline(
            &[
                OisSample {
                    t_ns: i64::MIN,
                    dx_px: 0.0,
                    dy_px: 0.0,
                },
                OisSample {
                    t_ns: i64::MAX,
                    dx_px: 1.0,
                    dy_px: 1.0,
                },
            ],
            0,
            0,
            0.5,
            1.0,
        );
        assert!(
            dx.is_finite() && dy.is_finite(),
            "OIS interpolation must stay finite at extreme timestamps, got ({dx}, {dy})"
        );
    }

    /// `rotations` must be empty (translation-only) or hold one matrix per luma frame. The
    /// sweep indexes `rot_t[k]` directly, so a short slice panics mid-capture today; it must
    /// instead return the NaN-depth refusal marker, in both the single-pass and tiled paths.
    #[test]
    fn rotation_warp_requires_one_matrix_per_frame() {
        let (w, h) = (8usize, 8usize);
        let frames = [
            vec![0.5_f64; w * h],
            vec![0.4_f64; w * h],
            vec![0.6_f64; w * h],
        ];
        let refs: Vec<&[f64]> = frames.iter().map(|f| f.as_slice()).collect();
        let baselines = [(0.0, 0.0), (0.001, 0.0), (0.002, 0.0)];
        let rotations = [MAT3_ID]; // one matrix for a three-frame burst
        let sep = separate_specular_and_micro_depth_with_rot(
            &refs, &baselines, &rotations, 4.0, 4.0, w, h, 400.0, 0.20, 0.30, 8,
        );
        let nan_count = sep.depth_m.iter().filter(|d| d.is_nan()).count();
        println!(
            "single-pass short rotation slice: NaN depths {nan_count}/{}",
            w * h
        );
        assert_eq!(
            nan_count,
            w * h,
            "a rotation slice shorter than the burst must mark every depth invalid, not index \
             out of bounds"
        );
        let tiled = separate_specular_and_micro_depth_tiled_with_rot(
            &refs, &baselines, &rotations, 4.0, 4.0, w, h, 400.0, 0.20, 0.30, 8, 4,
        );
        assert_eq!(
            tiled.depth_m.iter().filter(|d| d.is_nan()).count(),
            w * h,
            "the tiled path must apply the same rotation-length refusal"
        );
    }
}

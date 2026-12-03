package com.abras.track.core

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** Yaw/pitch/roll in degrees, OpenTrack order. */
data class EulerDeg(val yawDeg: Double, val pitchDeg: Double, val rollDeg: Double)

/**
 * Unit quaternion `w + xi + yj + zk` in the Z-Y-X (yaw-pitch-roll) convention of the PC
 * side (`abras-core/src/tracking.rs`): `R = Rz(yaw) * Ry(pitch) * Rx(roll)`.
 *
 * The pose filter runs in quaternion space so the +179 -> -179 degree step is a 2 degree
 * rotation, not a 358 degree one, and there is no Euler singularity inside the filter.
 */
data class Quat(val w: Double, val x: Double, val y: Double, val z: Double) {

    fun norm(): Double = sqrt(w * w + x * x + y * y + z * z)

    fun normalized(): Quat {
        val n = norm()
        if (n <= 0.0 || !n.isFinite()) return IDENTITY
        val inv = 1.0 / n
        return Quat(w * inv, x * inv, y * inv, z * inv)
    }

    /** Conjugate; for a unit quaternion this is the inverse rotation. */
    fun conj(): Quat = Quat(w, -x, -y, -z)

    fun dot(other: Quat): Double = w * other.w + x * other.x + y * other.y + z * other.z

    /** Hamilton product `this * other` (apply [other], then `this`). */
    operator fun times(other: Quat): Quat = Quat(
        w = w * other.w - x * other.x - y * other.y - z * other.z,
        x = w * other.x + x * other.w + y * other.z - z * other.y,
        y = w * other.y - x * other.z + y * other.w + z * other.x,
        z = w * other.z + x * other.y - y * other.x + z * other.w,
    )

    /** Geodesic angle to [other] in radians, on `[0, pi]`; `q` and `-q` are equal. */
    fun angleTo(other: Quat): Double {
        val rel = conj() * other
        val sinHalf = sqrt(rel.x * rel.x + rel.y * rel.y + rel.z * rel.z)
        return 2.0 * atan2(sinHalf, abs(rel.w))
    }

    /**
     * Rotation vector `Log(self)` in radians: direction is the axis, length the angle,
     * on `[0, pi]`. `q` and `-q` give the same vector. Mirrors the PC implementation,
     * including the first-order branch near the identity.
     */
    fun log(): DoubleArray {
        val q = if (w < 0.0) Quat(-w, -x, -y, -z) else this
        val sinHalf = sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
        val angle = 2.0 * atan2(sinHalf, q.w)
        return if (sinHalf > 1e-12) {
            val scale = angle / sinHalf
            doubleArrayOf(q.x * scale, q.y * scale, q.z * scale)
        } else {
            val scale = 2.0 * (1.0 + sinHalf * sinHalf / 6.0)
            doubleArrayOf(q.x * scale, q.y * scale, q.z * scale)
        }
    }

    fun isFinite(): Boolean =
        w.isFinite() && x.isFinite() && y.isFinite() && z.isFinite()

    companion object {
        val IDENTITY = Quat(1.0, 0.0, 0.0, 0.0)

        /** Yaw/pitch/roll degrees (OpenTrack order) to a unit quaternion. */
        fun fromYawPitchRollDeg(yawDeg: Double, pitchDeg: Double, rollDeg: Double): Quat {
            val sy = sin(0.5 * Math.toRadians(yawDeg))
            val cy = cos(0.5 * Math.toRadians(yawDeg))
            val sp = sin(0.5 * Math.toRadians(pitchDeg))
            val cp = cos(0.5 * Math.toRadians(pitchDeg))
            val sr = sin(0.5 * Math.toRadians(rollDeg))
            val cr = cos(0.5 * Math.toRadians(rollDeg))
            return Quat(
                w = cy * cp * cr + sy * sp * sr,
                x = cy * cp * sr - sy * sp * cr,
                y = cy * sp * cr + sy * cp * sr,
                z = sy * cp * cr - cy * sp * sr,
            ).normalized()
        }

        fun fromEuler(euler: EulerDeg): Quat =
            fromYawPitchRollDeg(euler.yawDeg, euler.pitchDeg, euler.rollDeg)

        /** Exponential map of a rotation vector (radians) back to a unit quaternion. */
        fun exp(v: DoubleArray): Quat {
            require(v.size == 3) { "rotation vector must have 3 components" }
            val angle = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            return if (angle < 1e-12) {
                Quat(1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]).normalized()
            } else {
                val axis = 1.0 / angle
                val s = sin(0.5 * angle)
                val c = cos(0.5 * angle)
                Quat(c, v[0] * axis * s, v[1] * axis * s, v[2] * axis * s)
            }
        }
    }
}

/**
 * Yaw/pitch/roll degrees of this rotation, matched to the PC side's Z-Y-X convention.
 * The pitch is on `[-90, 90]`; at exactly +/-90 degrees only `roll - yaw` (respectively
 * `roll + yaw`) is observable and the yaw is gauged to zero, as on the PC.
 */
fun Quat.toEulerDeg(): EulerDeg {
    val q = normalized()
    val (w, x, y, z) = q
    val r00 = 1.0 - 2.0 * (y * y + z * z)
    val r01 = 2.0 * (x * y - w * z)
    val r10 = 2.0 * (x * y + w * z)
    val r11 = 1.0 - 2.0 * (x * x + z * z)
    val r20 = 2.0 * (x * z - w * y)
    val r21 = 2.0 * (y * z + w * x)
    val r22 = 1.0 - 2.0 * (x * x + y * y)
    val pitch = kotlin.math.asin((-r20).coerceIn(-1.0, 1.0))
    val (yaw, roll) = if (cos(pitch) > 1e-9) {
        atan2(r10, r00) to atan2(r21, r22)
    } else if (r20 >= 0.0) {
        // Pitch = -90 deg: only roll + yaw is observable; gauge yaw = 0.
        0.0 to atan2(-r01, r11)
    } else {
        // Pitch = +90 deg: only roll - yaw is observable; gauge yaw = 0.
        0.0 to atan2(r01, r11)
    }
    return EulerDeg(
        yawDeg = Math.toDegrees(yaw),
        pitchDeg = Math.toDegrees(pitch),
        rollDeg = Math.toDegrees(roll),
    )
}

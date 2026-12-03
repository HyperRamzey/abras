package com.abras.track.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * The 1-euro filter of Casiez, Roussel & Vogel (CHI 2012) for one scalar channel.
 *
 * Per sample, with `dt` seconds since the previous sample:
 * - `tau = 1 / (2 * pi * cutoff)` and `alpha = 1 / (1 + tau / dt)`;
 * - the derivative is low-passed at [derivativeCutoffHz];
 * - the positional cutoff is `minCutoffHz + beta * |filtered derivative|`, so fast motion
 *   raises the cutoff (less lag) and slow motion lowers it (more jitter suppression).
 *
 * The first sample initializes the state instead of ramping from zero.
 */
class OneEuroFilter(
    val minCutoffHz: Double = 0.8,
    val beta: Double = 0.04,
    val derivativeCutoffHz: Double = 1.0,
) {
    init {
        require(minCutoffHz.isFinite() && minCutoffHz > 0.0) {
            "minCutoffHz must be finite and > 0, got $minCutoffHz"
        }
        require(beta.isFinite() && beta >= 0.0) { "beta must be finite and >= 0, got $beta" }
        require(derivativeCutoffHz.isFinite() && derivativeCutoffHz > 0.0) {
            "derivativeCutoffHz must be finite and > 0, got $derivativeCutoffHz"
        }
    }

    private var previousRaw: Double? = null
    private var filtered = 0.0
    private var derivativeHat = 0.0

    /** Cutoff used by the last [filter] call (Hz). */
    var lastCutoffHz: Double = minCutoffHz
        private set

    /** Low-passed derivative of the last [filter] call (signal units per second). */
    var lastDerivative: Double = 0.0
        private set

    fun filter(value: Double, dtSeconds: Double): Double {
        require(value.isFinite()) { "value must be finite, got $value" }
        require(dtSeconds.isFinite() && dtSeconds > 0.0) {
            "dtSeconds must be finite and > 0, got $dtSeconds"
        }
        val previous = previousRaw
        val derivative = if (previous == null) 0.0 else (value - previous) / dtSeconds
        derivativeHat += alpha(derivativeCutoffHz, dtSeconds) * (derivative - derivativeHat)
        val cutoff = minCutoffHz + beta * abs(derivativeHat)
        lastDerivative = derivativeHat
        lastCutoffHz = cutoff
        filtered = if (previous == null) {
            value
        } else {
            filtered + alpha(cutoff, dtSeconds) * (value - filtered)
        }
        previousRaw = value
        return filtered
    }

    fun reset() {
        previousRaw = null
        filtered = 0.0
        derivativeHat = 0.0
        lastCutoffHz = minCutoffHz
        lastDerivative = 0.0
    }

    companion object {
        /** `1 / (1 + tau / dt)` with `tau = 1 / (2 * pi * cutoff)`. */
        fun alpha(cutoffHz: Double, dtSeconds: Double): Double {
            require(cutoffHz.isFinite() && cutoffHz > 0.0) {
                "cutoffHz must be finite and > 0, got $cutoffHz"
            }
            require(dtSeconds.isFinite() && dtSeconds > 0.0) {
                "dtSeconds must be finite and > 0, got $dtSeconds"
            }
            val tau = 1.0 / (2.0 * PI * cutoffHz)
            return 1.0 / (1.0 + tau / dtSeconds)
        }
    }
}

/**
 * 1-euro pose smoothing, lifted to SO(3) exactly as the PC side does
 * (`abras-core/src/tracking.rs`, `PoseFilter`):
 *
 * - the angular derivative is `omega = Log(q_t * q_{t-1}^-1) / dt`, low-passed per axis at
 *   [derivativeCutoffHz];
 * - the cutoff is `(minCutoffHz + beta * ||omega_hat||) * confidence`, clamped to
 *   `[0.05, 1]` on the confidence factor, so a weak model reading can only smooth harder;
 * - the positional update is `q_hat = Exp(alpha * Log(q * q_hat^-1)) * q_hat`.
 *
 * Translation is filtered per channel with [OneEuroFilter]. The first sample after
 * construction or [reset] initializes the state, so the output never ramps up from zero.
 */
class PoseSmoother(
    val minCutoffHz: Double = 0.8,
    val beta: Double = 0.04,
    val derivativeCutoffHz: Double = 1.0,
) {
    init {
        require(minCutoffHz.isFinite() && minCutoffHz > 0.0) { "bad minCutoffHz" }
        require(beta.isFinite() && beta >= 0.0) { "bad beta" }
        require(derivativeCutoffHz.isFinite() && derivativeCutoffHz > 0.0) { "bad derivativeCutoffHz" }
    }

    private var filtered = Quat.IDENTITY
    private var previousRaw: Quat? = null
    private val derivativeHat = DoubleArray(3)
    private val xFilter = OneEuroFilter(minCutoffHz, beta, derivativeCutoffHz)
    private val yFilter = OneEuroFilter(minCutoffHz, beta, derivativeCutoffHz)
    private val zFilter = OneEuroFilter(minCutoffHz, beta, derivativeCutoffHz)

    /** Cutoff of the last orientation update (Hz); [minCutoffHz] before the first sample. */
    var lastCutoffHz: Double = minCutoffHz
        private set

    /** Low-passed angular speed of the last update (rad/s). */
    var lastAngularSpeedRadS: Double = 0.0
        private set

    fun update(pose: Pose, confidence: Double, dtSeconds: Double): Pose {
        require(dtSeconds.isFinite() && dtSeconds > 0.0) {
            "dtSeconds must be finite and > 0, got $dtSeconds"
        }
        val target = Quat.fromYawPitchRollDeg(pose.yawDeg, pose.pitchDeg, pose.rollDeg)
        val previous = previousRaw
        if (previous == null) {
            filtered = target
            previousRaw = target
            val x = xFilter.filter(pose.xCm, dtSeconds)
            val y = yFilter.filter(pose.yCm, dtSeconds)
            val z = zFilter.filter(pose.zCm, dtSeconds)
            return pose.copy(xCm = x, yCm = y, zCm = z)
        }

        val omega = (target * previous.conj()).log()
        val derivativeAlpha = OneEuroFilter.alpha(derivativeCutoffHz, dtSeconds)
        for (i in 0..2) {
            derivativeHat[i] += derivativeAlpha * (omega[i] / dtSeconds - derivativeHat[i])
        }
        previousRaw = target
        val speed = sqrt(
            derivativeHat[0] * derivativeHat[0] +
                derivativeHat[1] * derivativeHat[1] +
                derivativeHat[2] * derivativeHat[2],
        )
        val confidenceFactor = confidence.coerceIn(0.0, 1.0).coerceAtLeast(0.05)
        val cutoff = (minCutoffHz + beta * speed) * confidenceFactor
        lastCutoffHz = cutoff
        lastAngularSpeedRadS = speed

        val alpha = OneEuroFilter.alpha(cutoff, dtSeconds)
        val step = (target * filtered.conj()).log()
        filtered = (Quat.exp(
            doubleArrayOf(step[0] * alpha, step[1] * alpha, step[2] * alpha),
        ) * filtered).normalized()
        val euler = filtered.toEulerDeg()
        return Pose(
            xCm = xFilter.filter(pose.xCm, dtSeconds),
            yCm = yFilter.filter(pose.yCm, dtSeconds),
            zCm = zFilter.filter(pose.zCm, dtSeconds),
            yawDeg = euler.yawDeg,
            pitchDeg = euler.pitchDeg,
            rollDeg = euler.rollDeg,
        )
    }

    fun reset() {
        filtered = Quat.IDENTITY
        previousRaw = null
        derivativeHat.fill(0.0)
        xFilter.reset()
        yFilter.reset()
        zFilter.reset()
        lastCutoffHz = minCutoffHz
        lastAngularSpeedRadS = 0.0
    }
}

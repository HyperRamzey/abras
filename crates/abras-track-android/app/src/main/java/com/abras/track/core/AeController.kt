package com.abras.track.core

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt
import kotlin.math.roundToLong

/** The three AE rows of the profile table. */
enum class AeMode { BRIGHT, DUSK, DARK }

/** One AE decision, ready for the Camera2 request keys. */
data class AeOutput(
    val mode: AeMode,
    val iso: Int,
    val exposureNs: Long,
    val frameDurationNs: Long,
    /** Normalized position inside the mode's log range, 0 = minimum, 1 = maximum. */
    val level: Double,
)

/**
 * Mode selection with hysteresis. The mode changes only after the luma has crossed the
 * threshold by [AeConfig.hysteresisY], so a scene hovering at a boundary cannot flap between
 * rows every frame.
 */
fun selectAeMode(config: AeConfig, y: Double, current: AeMode): AeMode {
    val enterBright = config.brightThresholdY + config.hysteresisY
    val leaveBright = config.brightThresholdY - config.hysteresisY
    val enterDark = config.darkThresholdY - config.hysteresisY
    val leaveDark = config.darkThresholdY + config.hysteresisY
    return when (current) {
        AeMode.BRIGHT -> when {
            y >= leaveBright -> AeMode.BRIGHT
            y <= enterDark -> AeMode.DARK
            else -> AeMode.DUSK
        }
        AeMode.DARK -> when {
            y <= leaveDark -> AeMode.DARK
            y >= enterBright -> AeMode.BRIGHT
            else -> AeMode.DUSK
        }
        AeMode.DUSK -> when {
            y >= enterBright -> AeMode.BRIGHT
            y <= enterDark -> AeMode.DARK
            else -> AeMode.DUSK
        }
    }
}

/**
 * Manual AE: `CONTROL_AE_MODE_OFF` closed loop over the face-ROI luma mean.
 *
 * ISO and exposure move together on a normalized logarithmic level inside the active mode's
 * ranges. The level is damped with a first-order lag whose time constant is
 * [AeConfig.dampingTauS] (the 1-euro-style smoothing is Phase 3; this is the deterministic
 * exponential damping the spec asks for). One step at 30 fps moves only a fraction
 * `1 - exp(-dt/tau)` of the way to the target, so a scene change cannot produce a one-frame
 * exposure jump.
 *
 * A mode switch carries the level across rows so the exposure factor `ISO * exposure` stays
 * continuous; without the carry, the same normalized level means a different absolute
 * exposure in each row and every switch would be a visible step.
 */
class AeController(
    private val config: AeConfig,
    initialMode: AeMode = AeMode.DUSK,
    initialLevel: Double = 0.5,
) {
    init {
        require(initialLevel.isFinite()) { "initialLevel must be finite" }
    }

    var mode: AeMode = initialMode
        private set

    /** Normalized log level inside the current mode's ranges, in [0, 1]. */
    var level: Double = initialLevel.coerceIn(0.0, 1.0)
        private set

    fun reset(initialMode: AeMode = AeMode.DUSK, initialLevel: Double = 0.5) {
        require(initialLevel.isFinite()) { "initialLevel must be finite" }
        mode = initialMode
        level = initialLevel.coerceIn(0.0, 1.0)
    }

    /** First request before any frame has been metered: current mode at the current level. */
    fun initialOutput(): AeOutput = outputFor(mode, level)

    fun update(yMean: Double, dtSeconds: Double): AeOutput {
        require(dtSeconds > 0.0) { "dtSeconds must be positive" }
        val previousMode = mode
        val previousRow = config.modeConfig(previousMode)
        val nextMode = selectAeMode(config, yMean, previousMode)
        val nextRow = config.modeConfig(nextMode)
        if (nextMode != previousMode) {
            level = carryLevel(previousRow, nextRow, level)
        }
        mode = nextMode

        // Proportional step in log-luma; saturates at the row bounds, then the damping lag
        // decides how fast the applied level follows it.
        val measured = yMean.coerceAtLeast(1.0)
        val desired = (level + LEVEL_GAIN * ln(nextRow.targetY / measured)).coerceIn(0.0, 1.0)
        val alpha = 1.0 - exp(-dtSeconds / config.dampingTauS)
        level = (level + alpha * (desired - level)).coerceIn(0.0, 1.0)

        return outputFor(nextMode, level)
    }

    private fun outputFor(mode: AeMode, level: Double): AeOutput {
        val row = config.modeConfig(mode)
        val cap = row.exposureCapNs()
        val exposure = logLerp(row.exposureMinNs.toDouble(), cap.toDouble(), level)
            .roundToLong()
            .coerceIn(row.exposureMinNs, cap)
        val iso = logLerp(row.isoMin.toDouble(), row.isoMax.toDouble(), level)
            .roundToInt()
            .coerceIn(row.isoMin, row.isoMax)
        return AeOutput(mode, iso, exposure, row.frameDurationNs, level)
    }

    /**
     * Level in `to` that keeps `ISO * exposure` equal to the factor `from` produces at `level`.
     * Both factors are exponential in the level, so the product is `exp(base + t * slope)` and
     * the carry is one linear solve, clamped to the target row.
     */
    private fun carryLevel(from: AeModeConfig, to: AeModeConfig, level: Double): Double {
        val fromIso = logLerp(from.isoMin.toDouble(), from.isoMax.toDouble(), level)
        val fromExposure = logLerp(
            from.exposureMinNs.toDouble(),
            from.exposureCapNs().toDouble(),
            level,
        )
        val logFactor = ln(fromIso) + ln(fromExposure)
        val slope = (ln(to.isoMax.toDouble()) - ln(to.isoMin.toDouble())) +
            (ln(to.exposureCapNs().toDouble()) - ln(to.exposureMinNs.toDouble()))
        if (slope <= 0.0) return 0.0
        val base = ln(to.isoMin.toDouble()) + ln(to.exposureMinNs.toDouble())
        return ((logFactor - base) / slope).coerceIn(0.0, 1.0)
    }

    private fun logLerp(a: Double, b: Double, t: Double): Double =
        if (a == b) a else exp(ln(a) + t * (ln(b) - ln(a)))

    companion object {
        /** Log-luma error gain per update before damping; 0.5 is a half-stop per frame. */
        const val LEVEL_GAIN: Double = 0.5
    }
}

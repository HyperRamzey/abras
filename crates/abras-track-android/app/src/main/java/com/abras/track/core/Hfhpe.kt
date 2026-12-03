package com.abras.track.core

import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * Head rotation from the HFHPE joint yaw/pitch/roll head plus the three von Mises
 * concentrations. Angles are in degrees with the model card's convention:
 *
 * - yaw: 0 = facing the camera, +90 = turned to the viewer's left, 180 = back of the head;
 * - pitch: positive = looking up, range about -120..+120;
 * - roll: positive = image counter-clockwise (top of the head toward the viewer's left).
 */
data class HeadPose(
    val yawDeg: Double,
    val pitchDeg: Double,
    val rollDeg: Double,
    val kappaYaw: Double,
    val kappaPitch: Double,
    val kappaRoll: Double,
) {
    init {
        val values = doubleArrayOf(yawDeg, pitchDeg, rollDeg, kappaYaw, kappaPitch, kappaRoll)
        require(values.all { it.isFinite() }) { "non-finite head pose $this" }
    }

    /**
     * Model confidence in `[0, 1]`: the mean of `kappa / (kappa + KAPPA_HALF)` over the
     * three angles. A von Mises concentration of [KAPPA_HALF] maps to 0.5; larger kappa
     * (tighter angle distribution) maps closer to 1. The map is monotonic and bounded,
     * which is what the v2 wire field and the PC filter's low-confidence tightening need.
     */
    val confidence: Double
        get() = (kappaConfidence(kappaYaw) + kappaConfidence(kappaPitch) +
            kappaConfidence(kappaRoll)) / 3.0

    companion object {
        /** Kappa at which the confidence map crosses 0.5. */
        const val KAPPA_HALF: Double = 10.0

        fun kappaConfidence(kappa: Double): Double =
            if (!kappa.isFinite() || kappa <= 0.0) 0.0 else kappa / (kappa + KAPPA_HALF)
    }
}

/** Pose-head boundary: a face crop in, one head rotation out (null when unusable). */
interface PoseHead : AutoCloseable {
    fun estimate(frame: LumaFrame, face: FaceDetection): HeadPose?
    override fun close() {}
}

data class HfhpeConfig(
    /** `hfhpe_vitt_ypr_kappa_128` takes 128x128; the 64 px export is a drop-in at 64. */
    val inputSize: Int = 128,
    /**
     * A YuNet face box is tighter than the whole-head box HFHPE was trained on; expand it
     * per side by this fraction before applying the model card's crop contract.
     */
    val headMargin: Double = 0.25,
    /** The model card's 5% expansion per side before squaring. */
    val squareMargin: Double = 0.05,
) {
    init {
        require(inputSize > 0) { "input size must be positive, got $inputSize" }
        require(headMargin.isFinite() && headMargin >= 0.0) { "bad head margin $headMargin" }
        require(squareMargin.isFinite() && squareMargin >= 0.0) { "bad square margin $squareMargin" }
    }
}

/**
 * HFHPE joint yaw/pitch/roll head over a [ModelRunner].
 *
 * Input contract (model card, section 3): RGB `center05` (`x / 127.5 - 1`), shape
 * `[1, 3, S, S]`; outputs `cos_sin` `[1, 6]` = `[cos_yaw, sin_yaw, cos_pitch, sin_pitch,
 * cos_roll, sin_roll]` and `kappa` `[1, 3]`. `angle_deg = degrees(atan2(sin, cos))`.
 */
class HfhpePoseHead(
    private val runner: ModelRunner,
    val config: HfhpeConfig = HfhpeConfig(),
) : PoseHead {

    private val inputName: String = runner.inputNames.firstOrNull()
        ?: throw ModelRunException("HFHPE model exposes no input")

    override fun estimate(frame: LumaFrame, face: FaceDetection): HeadPose? {
        val input = ModelInput.hfhpeInput(
            frame = frame,
            face = face,
            size = config.inputSize,
            headMargin = config.headMargin,
            squareMargin = config.squareMargin,
        )
        val size = config.inputSize.toLong()
        val outputs = runner.run(
            inputName,
            FloatTensor(longArrayOf(1, 3, size, size), input),
        )
        val cosSin = outputs["cos_sin"]
            ?: throw ModelRunException("HFHPE output 'cos_sin' missing (got ${outputs.keys})")
        val kappa = outputs["kappa"]
            ?: throw ModelRunException("HFHPE output 'kappa' missing (got ${outputs.keys})")
        return HfhpePostprocess.decode(cosSin.data, kappa.data)
    }

    override fun close() = runner.close()
}

/** Pure HFHPE postprocessing, testable with synthetic tensors. */
object HfhpePostprocess {

    /**
     * Decode the unit-vector pairs to degrees. Returns null when a biternion is degenerate
     * (both components ~0), which means the graph emitted no usable rotation for that axis.
     */
    fun decode(cosSin: FloatArray, kappa: FloatArray): HeadPose? {
        require(cosSin.size == 6) { "cos_sin must have 6 values, got ${cosSin.size}" }
        require(kappa.size == 3) { "kappa must have 3 values, got ${kappa.size}" }
        require(kappa.all { it.isFinite() }) { "kappa contains a non-finite value" }
        val angles = DoubleArray(3)
        for (axis in 0..2) {
            val cosValue = cosSin[2 * axis].toDouble()
            val sinValue = cosSin[2 * axis + 1].toDouble()
            if (!cosValue.isFinite() || !sinValue.isFinite()) return null
            if (sqrt(cosValue * cosValue + sinValue * sinValue) < 1e-9) return null
            angles[axis] = Math.toDegrees(atan2(sinValue, cosValue))
        }
        return HeadPose(
            yawDeg = angles[0],
            pitchDeg = angles[1],
            rollDeg = angles[2],
            kappaYaw = kappa[0].toDouble(),
            kappaPitch = kappa[1].toDouble(),
            kappaRoll = kappa[2].toDouble(),
        )
    }
}

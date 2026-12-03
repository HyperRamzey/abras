package com.abras.track.core

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class HfhpeTest {

    private fun biternion(deg: Double): FloatArray = floatArrayOf(
        cos(Math.toRadians(deg)).toFloat(),
        sin(Math.toRadians(deg)).toFloat(),
    )

    @Test
    fun decodesTheThreeAngles() {
        val cosSin = biternion(10.0) + biternion(5.0) + biternion(-3.0)
        val pose = HfhpePostprocess.decode(cosSin, floatArrayOf(20f, 10f, 0f))!!
        assertEquals(10.0, pose.yawDeg, 1e-4)
        assertEquals(5.0, pose.pitchDeg, 1e-4)
        assertEquals(-3.0, pose.rollDeg, 1e-4)
        assertEquals(20.0, pose.kappaYaw, 0.0)
        assertEquals(10.0, pose.kappaPitch, 0.0)
        assertEquals(0.0, pose.kappaRoll, 0.0)
        // (20/30 + 10/20 + 0) / 3
        assertEquals(0.38888888888888884, pose.confidence, 1e-15)
    }

    @Test
    fun anglesWrapAcrossPlusMinus180() {
        val pose = HfhpePostprocess.decode(
            biternion(350.0) + biternion(-190.0) + biternion(180.0),
            floatArrayOf(1f, 1f, 1f),
        )!!
        assertEquals(-10.0, pose.yawDeg, 1e-4)
        assertEquals(170.0, pose.pitchDeg, 1e-4)
        assertEquals(180.0, kotlin.math.abs(pose.rollDeg), 1e-3)
    }

    @Test
    fun degenerateBiternionReturnsNull() {
        assertNull(HfhpePostprocess.decode(floatArrayOf(0f, 0f, 1f, 0f, 1f, 0f), floatArrayOf(1f, 1f, 1f)))
        assertNull(
            HfhpePostprocess.decode(
                floatArrayOf(Float.NaN, 0f, 1f, 0f, 1f, 0f),
                floatArrayOf(1f, 1f, 1f),
            ),
        )
    }

    @Test
    fun wrongTensorShapesAreRejected() {
        assertThrows(IllegalArgumentException::class.java) {
            HfhpePostprocess.decode(FloatArray(5), floatArrayOf(1f, 1f, 1f))
        }
        assertThrows(IllegalArgumentException::class.java) {
            HfhpePostprocess.decode(FloatArray(6) { 1f }, floatArrayOf(1f, 1f))
        }
        assertThrows(IllegalArgumentException::class.java) {
            HfhpePostprocess.decode(FloatArray(6) { 1f }, floatArrayOf(Float.NaN, 1f, 1f))
        }
    }

    @Test
    fun kappaConfidenceIsBoundedAndMonotonic() {
        assertEquals(0.0, HeadPose.kappaConfidence(-1.0), 0.0)
        assertEquals(0.0, HeadPose.kappaConfidence(0.0), 0.0)
        assertEquals(0.0, HeadPose.kappaConfidence(Double.NaN), 0.0)
        assertEquals(0.5, HeadPose.kappaConfidence(HeadPose.KAPPA_HALF), 0.0)
        assertEquals(0.9, HeadPose.kappaConfidence(90.0), 1e-15)
        assertTrueOrdered(HeadPose.kappaConfidence(1.0), HeadPose.kappaConfidence(5.0), HeadPose.kappaConfidence(50.0))
    }

    private fun assertTrueOrdered(vararg values: Double) {
        for (i in 1 until values.size) {
            org.junit.Assert.assertTrue("not increasing at $i: ${values.toList()}", values[i] > values[i - 1])
        }
    }

    private class FakeRunner(
        private val cosSin: FloatArray,
        private val kappa: FloatArray,
    ) : ModelRunner {
        override val inputNames: List<String> = listOf("input")
        override val outputNames: List<String> = listOf("cos_sin", "kappa")
        var lastShape: LongArray? = null
        var lastData: FloatArray? = null

        override fun run(inputName: String, input: FloatTensor): Map<String, FloatTensor> {
            lastShape = input.shape
            lastData = input.data
            return mapOf(
                "cos_sin" to FloatTensor(longArrayOf(1, 6), cosSin),
                "kappa" to FloatTensor(longArrayOf(1, 3), kappa),
            )
        }
    }

    @Test
    fun poseHeadFeedsCentre05AndDecodesTheOutputs() {
        val runner = FakeRunner(
            cosSin = floatArrayOf(1f, 0f, 1f, 0f, 1f, 0f),
            kappa = floatArrayOf(10f, 10f, 10f),
        )
        val head = HfhpePoseHead(runner, HfhpeConfig(inputSize = 8))
        val frame = LumaFrame(8, 8, ByteArray(64) { 255.toByte() })
        val face = FaceDetection(left = 3.0, top = 3.0, width = 2.0, height = 2.0, score = 0.9)
        val pose = head.estimate(frame, face)!!
        assertEquals(0.0, pose.yawDeg, 1e-6)
        assertEquals(0.0, pose.pitchDeg, 1e-6)
        assertEquals(0.0, pose.rollDeg, 1e-6)
        assertEquals(0.5, pose.confidence, 1e-15)
        assertArrayEquals(longArrayOf(1, 3, 8, 8), runner.lastShape!!)
        assertEquals(3 * 8 * 8, runner.lastData!!.size)
        for (v in runner.lastData!!) assertEquals(1.0f, v, 0f)
    }

    @Test
    fun poseHeadRejectsMissingOutputs() {
        val runner = object : ModelRunner {
            override val inputNames = listOf("input")
            override val outputNames = listOf("cos_sin")
            override fun run(inputName: String, input: FloatTensor) =
                mapOf("cos_sin" to FloatTensor(longArrayOf(1, 6), floatArrayOf(1f, 0f, 1f, 0f, 1f, 0f)))
        }
        val head = HfhpePoseHead(runner, HfhpeConfig(inputSize = 4))
        assertThrows(ModelRunException::class.java) {
            head.estimate(
                LumaFrame(4, 4, ByteArray(16) { 100.toByte() }),
                FaceDetection(1.0, 1.0, 2.0, 2.0, 0.9),
            )
        }
    }
}
